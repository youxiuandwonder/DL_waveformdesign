"""Frozen native confirmation of the joined-frame T8 continuation."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from audit.evidence import write_case
from audit.energy_only_bound import analyze as energy_bound
from audit.independent_reference import load_case, verify_case
from ntn_v2.baselines import receiver_support
from ntn_v2.metrics import qpsk
from ntn_v3.optimization_continuous import Chart, tensor
from .optimization import (
    WORKER, candidate_bank, cell_channels, choose, configure, matrices,
    point_score, trial,
)
from .optimization_audit import continuous, exact_interval
from .optimization_fit import BatchProfile, dense_coordinates, save_json, search

CONFIG = Path("configs/ntn_v4/optimization_continuity_confirm.json")
OUTPUT = Path("results/ntn_v4/optimization_continuity_confirm")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_hash(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Frozen reference hash differs for {path}")


def original_archives(path):
    first = read(path)["rows"][0]["paired_cases"]
    return {name:load_case(Path(first[name]["raw"]))[0]["G"] for name in ("H0","H1","Fixed_ser_control")}


def prior_pool(spec, out, geom, structure, bank):
    """Reconstruct the previously selected H0/H1 designs with their fixed array gauge."""
    source = Path(spec["source_report"])
    check_hash(source,spec["source_report_sha256"])
    data = read(source)
    fitted = Path("results/ntn_v4/optimization_checkpoints")/spec["source_fit_signature"][:16]
    verified = original_archives(source)
    pool = dict(bank)
    for name, checkpoint in (("H0","H0-R5"),("H1","H1-CH6-R5")):
        for family, diagnostic in data[name]["trace"].items():
            if diagnostic["independent_resource_check"]["passed"]:
                result = read(fitted/f"{checkpoint}-{family}.json")
                if len(result["trace"]) != 3:
                    raise ValueError("Prior fit did not finish the registered search segments")
                chart = Chart(family,geom.g,structure,geom.blocks)
                pool[f"{name}-{family}"] = chart(tensor(result["best_coordinates"])).numpy()
        winner = pool[data[name]["winner"]]
        np.testing.assert_allclose(winner,verified[name],rtol=0,atol=1e-13)
        if name == "H0":
            pool["H0"] = winner
    if data["Fixed_ser_control"] != spec["frozen_baseline"]:
        raise ValueError("Pre-existing baseline differs from the frozen confirmation")
    fixed = pool[spec["frozen_baseline"]]
    np.testing.assert_allclose(fixed,verified["Fixed_ser_control"],rtol=0,atol=1e-13)
    arrays = {k:hashlib.sha256(np.ascontiguousarray(v).view(np.uint8)).hexdigest() for k,v in pool.items()}
    save_json(out/"candidate_hashes.json",arrays)
    return pool,fixed


def resource_backoff(c, geom, endpoint, fixed, config, training, validation):
    largest = max(map(abs,geom.active))
    def measure(g, words):
        return continuous(g,words,geom.fft+geom.cp,geom.blocks,largest,geom.fft)
    reference = measure(geom.g,training)
    limits = np.array([config["two_frame_max_p99_papr_db_increase"],config["two_frame_max_oob_db_increase"]])
    left = c.left
    noise = c.variance*c.a@c.a.conj().T
    energy_root = np.linalg.norm(geom.g)
    cp = geom.g

    def loss(matrix):
        k = left@matrix
        b = np.linalg.solve(k@k.conj().T+noise,k).conj().T
        error = b@k-np.eye(len(k))
        return float((np.linalg.norm(error)**2+np.trace(b@noise@b.conj().T).real)/len(k))

    chosen, winner, objective = cp, "CP", loss(cp)
    proposals = []
    for name,anchor in (("CP",cp),("strongest_fixed",fixed)):
        for weight in config["boundary_ratios"]:
            matrix = (1-weight)*anchor+weight*endpoint
            matrix *= energy_root/np.linalg.norm(matrix)
            slacks = np.array(measure(matrix,training)[:2])-reference[:2]-limits
            adequate = bool(max(slacks)<=-config["two_frame_training_buffer_db"])
            value = loss(matrix)
            proposals.append({"anchor":name,"weight":weight,"mse":value,"slacks_db":slacks.tolist(),
                              "passed_with_training_margin":adequate})
            if adequate and value < objective:
                chosen,winner,objective = matrix,f"{name}/{weight:g}",value
    held = np.array(measure(chosen,validation)[:2])-measure(cp,validation)[:2]-limits
    held_pass = bool(max(held)<=0)
    return (chosen if held_pass else cp), {
        "selection_before_holdout":winner,"design_mse":objective,"calibration_scan":proposals,
        "held_slacks_db":held.tolist(),"held_passed":held_pass,"realized_policy":winner if held_pass else "CP fallback"}


def validate_shard(path, seeds, phase_fingerprint):
    data = read(path)
    if data["phase_fingerprint"] != phase_fingerprint or data["seed"] not in seeds:
        raise ValueError(f"Checkpoint fingerprint or seed differs for {path}")
    for case in data["cases"].values():
        link = Path(case["path"])
        if digest(link)!=case["sha256"] or digest(link.with_suffix(".json"))!=case["sidecar_sha256"]:
            raise ValueError(f"Checkpoint evidence differs for {link}")
    return data


def archive(out, c, g, b, a, x, noise, geom, metric, label, protocol_hash, code, resource):
    public = out/"cases"/f"{c.seed}-{label}.npz"
    y = x@(c.h@g).T+noise
    recovered = y@a.T@b.T
    metadata = {"case_id":public.stem,"generation_command":"python -m ntn_v4.optimization_continuity_confirm",
                "code_version":code,"config_sha256":protocol_hash,"original_metrics":metric,
                "seeds":{"channel":c.seed,"words":c.seed+100000000,"noise":c.seed+200000000},
                "csi":{"condition":"ideal receive and current-H transmit for continuity T8 only","channel":c.meta},
                "resources":resource}
    write_case(public,metadata,H_true=c.h,left_est=c.left,G=g,A=a,B=b,Cn=np.float64(c.variance),x=x,n=noise,y=y,
               x_hat=recovered,K_eff=b@a@c.h@g,
               symbol_index=np.repeat(np.arange(geom.blocks),len(geom.active)),
               frequency_index=np.tile(geom.active,geom.blocks),time_index=np.arange(len(c.h)))
    verify_case(public)
    return {"path":str(public),"sha256":digest(public),"sidecar_sha256":digest(public.with_suffix(".json"))}


def score_draw(c, spec, support, geom, structure, pool, fixed, gate, isolated, training, validation, out, fingerprint, code):
    chart = Chart("T8",geom.g,structure,geom.blocks)
    stack = matrices([c])
    warm_id = choose(pool,stack,support)
    center = np.clip(dense_coordinates(pool[warm_id]),chart.lower,chart.upper)
    profile = BatchProfile(chart,gate,*stack,support)
    coords,diagnostics = search(profile,center,spec["dense_budget"],out/"search"/f"{c.seed}.json")
    grown = chart(tensor(coords)).detach().numpy()
    warm_screen = isolated.check(grown,"validation")
    endpoint = grown if warm_screen["passed"] else fixed
    selected,resources = resource_backoff(c,geom,endpoint,fixed,spec,training,validation)
    words,noise,_ = trial(geom,c.seed,spec["snr_db"],spec["symbol_words"])
    labels = {"CP":geom.g,"fixed":fixed,"continuity":selected}
    results,cases = {},{}
    for name,g in labels.items():
        row,b,a = point_score(c,g,support,words,noise,geom)
        results[name] = row
        status = resources if name=="continuity" else {"candidate":name}
        cases[name] = archive(out,c,g,b,a,words,noise,geom,row,name,digest(CONFIG),code,status)
    return {"seed":c.seed,"phase_fingerprint":fingerprint,"warm_start":warm_id,"one_frame_endpoint":warm_screen,
            "optimizer":diagnostics,"boundary_policy":resources,"results":results,"cases":cases}


def independent_summary(spec,rows,out):
    """Reconstruct all decisions from the actual archives and compare paired integer errors."""
    observed = {method:[] for method in ("CP","fixed","continuity")}
    bounds=[]
    for row in rows:
        loaded={}
        for key,case in row["cases"].items():
            path=Path(case["path"])
            reconstructed=verify_case(path)["decisions"]
            np.testing.assert_equal(reconstructed["symbol_errors"],row["results"][key]["symbol_errors"])
            observed[key].append(reconstructed["symbol_errors"])
            loaded[key]=load_case(path)[0]
        for field in ("H_true","A","x","n","Cn"):
            if not all(np.array_equal(loaded[key][field],loaded["CP"][field]) for key in loaded):
                raise ValueError(f"Unpaired test input {field} on seed {row['seed']}")
        bounds.append(energy_bound(Path(row["cases"]["continuity"]["path"])))
    nwords = rows[0]["results"]["CP"]["symbols"]
    metrics={}
    for baseline in ("fixed","CP"):
        gains=(np.asarray(observed[baseline])-observed["continuity"])/nwords
        ci=exact_interval(gains,spec["bootstrap"])
        metrics[baseline]={"gain_absolute_ser":float(gains.mean()),"ci95":ci.tolist(),"per_seed_gain":gains.tolist()}
    primary=metrics["fixed"]
    primary["above_registered_minimum"]=primary["ci95"][0]>spec["bootstrap"]["min_effect_absolute_ser"]
    summary={"contrasts":metrics,"n_physical_seeds":len(rows),"seeds":[r["seed"] for r in rows],
             "all_symbol_error_counts":observed,"symbols_per_seed":nwords,
             "mean_ser":{k:float(np.mean(v)/nwords) for k,v in observed.items()},
             "dense_passed_one_frame":sum(r["one_frame_endpoint"]["passed"] for r in rows),
             "policy_passed_joined_frame":sum(r["boundary_policy"]["held_passed"] for r in rows),
             "archives_independently_reconstructed":len(rows)*3,
             "energy_only_oracle_brackets":bounds,"scope":"frozen native current-H policy; two-frame resource control"}
    save_json(out/"confirmation.json",summary)
    return summary


def run(config,output,worker,workers,audit_only=False):
    spec = read(config)
    if config.resolve()!=CONFIG.resolve():
        raise ValueError("This confirmation identifies its frozen protocol by repository path")
    seeds = list(range(spec["channel_first_seed"],spec["channel_first_seed"]+spec["channel_count"]))
    if not set(seeds).isdisjoint(range(1576100,1576116)):
        raise ValueError("Overlap with the original CH6 evaluation")
    commit = subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    checked = subprocess.check_output(["git","show",f"HEAD:{config}"])
    if checked != config.read_bytes():
        raise ValueError("The commit must contain the exact frozen protocol")
    original = Path(spec["source_optimization_protocol"])
    check_hash(original,spec["source_optimization_protocol_sha256"])
    prior_stage,cfg,geom,upstream,v3,structure,resources,_,isolated,gate,_,_=configure(
        original,output,skip_classical=False)
    support=receiver_support(geom.blocks,geom.active,spec["rx"])
    audited=[]
    if audit_only:
        fingerprints={read(output/"shards"/f"{seed}.json")["phase_fingerprint"] for seed in seeds}
        if len(fingerprints)!=1:
            raise ValueError("Multiple experimental fingerprints")
        fingerprint=fingerprints.pop()
        audited=[validate_shard(output/"shards"/f"{seed}.json",seeds,fingerprint) for seed in seeds]
    else:
        bank,_,_=candidate_bank(geom,structure,v3,resources,isolated,False)
        pool,fixed=prior_pool(spec,output,geom,structure,bank)
        dependencies = [CONFIG, Path(__file__), Path(__file__).with_name("optimization_fit.py"),
                        Path(__file__).with_name("optimization_audit.py"), output/"candidate_hashes.json"]
        fingerprint=hashlib.sha256(b"\0".join(f.read_bytes() for f in dependencies)).hexdigest()
        training=qpsk(spec["resource_training_seed"],spec["resource_training_words"],geom.dimension)
        holdout=qpsk(spec["resource_evaluation_seed"],spec["resource_evaluation_words"],geom.dimension)
        target={"native":spec["native"],"snr_db":spec["snr_db"],
                "evaluation_seeds":{"start":seeds[0],"count":len(seeds)}}
        material=output/"native"
        material.mkdir(parents=True,exist_ok=True)
        states=cell_channels(target,"evaluation",cfg,geom,upstream,v3,structure,worker,material,workers)
        for c in states:
            path=output/"shards"/f"{c.seed}.json"
            shard = validate_shard(path,seeds,fingerprint) if path.is_file() else None
            if shard is None:
                shard=score_draw(c,spec,support,geom,structure,pool,fixed,gate,isolated,training,holdout,
                                 output,fingerprint,commit)
                save_json(path,shard)
            audited.append(shard)
            print(c.seed,shard["boundary_policy"]["realized_policy"],flush=True)
    final = independent_summary(spec,audited,output)
    print(final["contrasts"]["fixed"],flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",type=Path,default=CONFIG)
    p.add_argument("--output",type=Path,default=OUTPUT)
    p.add_argument("--worker",type=Path,default=WORKER)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--audit-only",action="store_true")
    a=p.parse_args()
    torch.set_num_threads(1)
    run(a.config,a.output,a.worker,a.workers,a.audit_only)


if __name__=="__main__":
    main()
