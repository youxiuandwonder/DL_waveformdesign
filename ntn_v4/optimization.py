"""Receiver-matched fixed, statistical and instant waveform headroom studies."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

from audit.independent_reference import verify_case
from ntn.link import load_upstream
from ntn_v2.baselines import fit_lmmse, receiver_support, support_latency
from ntn_v2.metrics import ResourceGate, conditioned_ser, hard_metrics, qpsk
from ntn_v2.run_search import frame, grid as upstream_grid
from ntn_v3.optimization_confirmation import WORKER, closed_bank
from ntn_v3.optimization_continuous import Chart, operator_metrics, tensor, write_evidence
from ntn_v3.optimization_repair import PopulationGate
from .optimization_fit import BatchProfile, batched_fit, closed_mse, dense_coordinates, save_json, search, support_groups
from .physical_grid import draw, geometry, seed_for, trial

CONFIG = Path("configs/ntn_v4/optimization.json")
ROOT = Path("results/ntn_v4")
BASELINE = "7f811c67a2397659f29de45003d447b600d811be"


@dataclass(frozen=True)
class Channel:
    seed: int
    h: np.ndarray
    a: np.ndarray
    variance: float
    meta: dict
    observed_a: np.ndarray | None = None
    left_est: np.ndarray | None = None

    @property
    def left(self):
        return self.a @ self.h


def digest_paths(paths):
    return hashlib.sha256(b"\0".join(Path(p).read_bytes() for p in paths)).hexdigest()


def configure(protocol, output, skip_classical=False):
    spec = json.loads(protocol.read_text())
    cfg = json.loads(Path(spec["grid"]).read_text())
    reference = json.loads(Path(spec["v3_reference"]).read_text())
    geom = geometry(cfg)
    upstream = load_upstream()
    v3 = reference["c"] | {"fft":geom.fft,"cp":geom.cp,"active":list(geom.active),
                           "blocks":geom.blocks,"sample_rate_hz":geom.fs}
    structure, actual = upstream_grid(upstream,v3)
    np.testing.assert_allclose(actual,geom.g,atol=1e-13)
    customize = spec["resource"]
    resources = reference["resources"] | {
        "qpsk_frames":customize["training_word_count"],"calibration_seed":customize["training_seed"],
        "validation_seed":customize["training_seed"]+1,
    }
    challenge = resources | {"qpsk_frames":customize["audit_word_count"],"validation_seed":customize["audit_seed"]}
    calibration = ResourceGate(geom.g,structure,geom.blocks,resources)
    independent = ResourceGate(geom.g,structure,geom.blocks,challenge)
    gate = PopulationGate(calibration)
    files = [protocol,spec["grid"],spec["v3_reference"],__file__,Path(__file__).with_name("optimization_fit.py"),
             Path(__file__).with_name("physical_grid.py")]
    if not skip_classical:
        files.append(Path(__file__).with_name("waveforms.py"))
    signature = digest_paths(files)
    out = output/"optimization_checkpoints"/signature[:16]
    out.mkdir(parents=True,exist_ok=True)
    return spec,cfg,geom,upstream,v3,structure,resources,calibration,independent,gate,out,signature


def cell_channels(cell, split, cfg, g, upstream, v3, structure, worker, out, workers):
    var = g.sample_power*10**(-cell["snr_db"]/10)
    if cell.get("native"):
        sample = cell[f"{split}_seeds"]
        seeds = range(sample["start"],sample["start"]+sample["count"])

        def one(seed):
            path = out/f"native-{seed}.npz"
            if path.is_file():
                with np.load(path,allow_pickle=False) as c:
                    return Channel(seed,c["h"],c["a"],var,json.loads(c["meta"].item()),c["pilot_a"],c["pilot_left"])
            observed = frame(upstream,structure,v3,cell["native"],seed,worker)
            ideal = observed.with_phase_mode("ideal")
            h,a = ideal._frame.link.channel_matrix(),ideal.analysis
            meta = observed.metadata
            pending = path.with_suffix(".part")
            with pending.open("wb") as stream:
                np.savez_compressed(stream,h=h,a=a,meta=np.asarray(json.dumps(meta)),
                                    pilot_a=observed.analysis,pilot_left=observed.left_est)
            pending.replace(path)
            return Channel(seed,h,a,var,meta,observed.analysis,observed.left_est)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(one,seeds))
    di = cfg["delay"].index(cell["delay"])
    ni = cfg["doppler"].index(cell["doppler"])
    cells = di*len(cfg["doppler"])+ni
    objects = []
    for i in range(cfg["draws"][split]):
        seed = seed_for(cfg,cells,split,i)
        physical = draw(g,cell["delay"],cell["doppler"],seed)
        objects.append(Channel(seed,physical.h,physical.a,var,physical.metadata))
    return objects


def matrices(records):
    left = np.stack([c.left for c in records])
    noise = np.stack([c.variance*c.a@c.a.conj().T for c in records])
    return left,noise


def candidate_bank(geom, structure, v3, resources, audit_gate, skip_classical):
    allowed, _, closure = closed_bank(geom.g,structure,v3,resources)
    raw = {"CP":geom.g, **{m.id:m.matrix for m in allowed if m.family!="T0"}}
    if not skip_classical:
        from .waveforms import classical_waveforms
        classical = classical_waveforms(geom.g,geom.fft,geom.cp,geom.active,geom.blocks,seed=1473050,max_doppler_index=1)
        classical.pop("AFDM-profile",None)
        raw.update(classical)
    bank, rejected, accepted_hashes = {}, {}, set()
    for name,g in raw.items():
        if name=="CP" or not np.allclose(g,geom.g,atol=1e-13):
            if g.shape!=geom.g.shape:
                rejected[name] = {"shape":list(g.shape)}
                continue
            check=audit_gate.check(g,"validation")
            if check["passed"]:
                key = hashlib.sha256(np.ascontiguousarray(g).view(np.uint8)).hexdigest()
                if key not in accepted_hashes:
                    bank[name]=g
                    accepted_hashes.add(key)
            else:
                rejected[name]=check["constraint_residuals"]
    if "CP" not in bank:
        raise ValueError("Baseline CP must be available")
    return bank,rejected,closure


def score_family(bank, stack, supports):
    l,c = stack
    groups = support_groups(supports)
    return {name:closed_mse(g,l,c,groups) for name,g in bank.items()}


def choose(bank, stack, supports, weights=None):
    scores=score_family(bank,stack,supports)
    return min(scores,key=lambda name:np.average(scores[name],weights=weights))


def select_hypothesis(stage, name, bank_base, geom, structure, support, records, gate, check, spec, checkpoint,
                      *, use_dense, previous=None, weights=None, native=False):
    stack = matrices(records)
    pool = dict(bank_base)
    groups = support_groups(support)
    scores = score_family(pool,stack,support)
    objective = lambda g:float(np.average(closed_mse(g,*stack,groups),weights=weights))
    chosen = min(scores,key=lambda name:np.average(scores[name],weights=weights))
    incumbent = pool[chosen]
    trace, fitted = {}, {}
    for family in ("T1","T4","T6","T8") if use_dense else ("T1",):
        chart = Chart(family,geom.g,structure,geom.blocks)
        start = chart.center
        if family=="T8":
            start = np.clip(dense_coordinates(incumbent),chart.lower,chart.upper)
        elif previous is not None and family in previous:
            start = previous[family]
        profile = BatchProfile(chart,gate,*stack,support,weights=weights)
        budgets = spec["native_budgets"] if native and family=="T8" else spec["warm_budgets"]
        values,info=search(profile,start,budgets,checkpoint/f"{stage}-{name}-{family}.json")
        alternative=chart(tensor(values)).detach().numpy()
        independently_checked=check.check(alternative,"validation")
        info["independent_resource_check"]=independently_checked
        trace[family]=info
        fitted[family]=values
        if independently_checked["passed"]:
            identifier=f"{stage}-{family}"
            pool[identifier]=alternative
            if objective(alternative)<objective(incumbent):
                chosen,incumbent=identifier,alternative
    return chosen,incumbent,trace,pool,fitted


def point_score(c,g,support,x,n,geom,observed=False):
    a = c.observed_a if observed else c.a
    left = c.left_est if observed else c.left
    b = fit_lmmse(left@g,c.variance*a@a.conj().T,support)
    y = x@(c.h@g).T+n
    estimation = y@a.T@b.T
    metrics = hard_metrics(estimation,x)
    bit_errors = int(np.count_nonzero((estimation.real>=0)!=(x.real>=0)) +
                     np.count_nonzero((estimation.imag>=0)!=(x.imag>=0)))
    metrics["ber"] = bit_errors/(2*x.size)
    metrics["bit_errors"] = bit_errors
    components=operator_metrics(c.h,a,g,b,c.variance,geom.blocks,len(geom.active))
    structural={"rank":int(np.linalg.matrix_rank(g)),"tx_covariance_distance_from_cp":
                float(np.linalg.norm(g@g.conj().T-geom.g@geom.g.conj().T)/np.linalg.norm(geom.g@geom.g.conj().T))}
    return metrics|components|structural,b,a


def paired(rows,left,right,stats,comparison_count=1):
    used=[r for r in rows if left in r["metrics"] and right in r["metrics"]]
    if not used:
        return {"status":"uncomputed"}
    draws=len(used)
    rng=np.random.default_rng(stats["seed"])
    index=rng.integers(0,draws,(stats["draws"],draws))
    p=stats["alpha"]/(2*comparison_count)
    result={"draws":draws,"seeds":[r["seed"] for r in used],"signed_gain_definition":"baseline minus alternative"}
    for key in ("ser","ber","mse","theory_mse"):
        if key=="theory_mse":
            delta=np.array([r["metrics"][left]["decomposition"]["total_mse"]-r["metrics"][right]["decomposition"]["total_mse"] for r in used])
        else:
            delta=np.array([r["metrics"][left][key]-r["metrics"][right][key] for r in used])
        boot=np.quantile(delta[index].mean(axis=1),[p,1-p]).tolist()
        result[key]={"mean":float(delta.mean()),"interval":boot,"by_seed":delta.tolist()}
    base=np.array([r["metrics"][left]["ser"] for r in used]).mean()
    result["ser_relative_to_mean_baseline"]=result["ser"]["mean"]/float(base) if base else None
    if result["ser"]["interval"][0]>stats["min_effect_absolute_ser"]:
        result["ser_conclusion"]="interval_above_minimum"
    elif result["ser"]["interval"][1]<stats["min_effect_absolute_ser"]:
        result["ser_conclusion"]="interval_below_minimum"
    else:
        result["ser_conclusion"]="inconclusive"
    return result


def evidence(output, metrics, methods, c, x, n, geom, structure, v3, signature, channel_id, cap, case_pairs):
    ids={}
    for name,(g,b,a,g_id) in methods.items():
        case=f"v4-opt-{channel_id}-{c.seed}-{cap}-{name}"
        checks=metrics[name].copy()
        write_evidence(output/"optimization_evidence",case,x,n,c.variance,g,a,b,c.h,c.left_est if c.left_est is not None else c.left,
                       structure,v3,{"case_id":case,"generation_command":"python -m ntn_v4.optimization","code_version":BASELINE+"+V4",
                                     "config_sha256":signature,"original_metrics":checks,"resources":{"candidate_id":g_id},
                                     "seeds":{"channel":c.seed,"words":c.seed+100000000,"noise":c.seed+200000000},
                                     "csi":{"receiver":cap,"condition":name,"channel":c.meta}})
        path=output/"optimization_evidence"/"cases"/f"{case}.npz"
        verified=verify_case(path)
        ids[name]={"raw":str(path),"manifest":str(path.with_suffix(".json")),"verified":verified["verified"]}
    case_pairs[str(c.seed)]=ids


def global_ser_control(records, support, bank, spec, geom, weights):
    """Classical/V3 baseline selected on paired development conditional QPSK SER."""
    scores={name:0.0 for name in bank}
    for record,weight in zip(records,weights):
        design=qpsk(record.seed+80000000,spec["ser_design_words"],geom.dimension)
        covariance=record.variance*record.a@record.a.conj().T
        for name,matrix in bank.items():
            h=record.left@matrix
            b=fit_lmmse(h,covariance,support)
            scores[name]+=weight*conditioned_ser(b@h,b@covariance@b.conj().T,design)
    return min(scores,key=scores.__getitem__)


def select_for_cell(cell, cap, support, geom, structure, records, bank, h0, gate, audit_gate, spec, cache):
    chosen0,g0,_,pool0,fit0=h0
    pooled={**bank,**pool0,"H0":g0}
    advanced=cap in spec["advanced_receivers"]
    fitted=select_hypothesis("H1",f"{cell['id']}-{cap}",pooled,geom,structure,support,records,gate,
                             audit_gate,spec,cache,use_dense=advanced,previous=fit0,native=bool(cell.get("native")))
    return {"H0_selection":chosen0,"H1":fitted}


def one_policy(cell, cap, i, c, support, geom, structure, spec, v3, h0, h1, fixed_ser,
               gate, independent, output, checkpoint, signature):
    cache=checkpoint/f"result-{cell['id']}-{cap}-{c.seed}.json"
    if cache.is_file():
        saved=json.loads(cache.read_text())
        if all(Path(e["raw"]).is_file() and Path(e["manifest"]).is_file()
               for e in saved.get("paired_cases",{}).values()):
            return saved
    h0_name,g0,_,_,_=h0
    h1_name,g1,_,bank,fit1=h1
    words,noise,_=trial(geom,c.seed,cell["snr_db"],spec["score_words"])
    methods={"CP":(geom.g,"CP"),"H0":(g0,h0_name),"H1":(g1,h1_name),
             "Fixed_ser_control":fixed_ser}
    advanced=cap in spec["advanced_receivers"]
    if cell.get("native"):
        methods["H3"]=(g1,h1_name)
    diagnostics={}
    if cell.get("native") or i<spec["h2_synthetic_draws"]:
        start=perf_counter_ns()
        stack=matrices([c])
        index=choose(bank,stack,support)
        selected=bank[index]
        if advanced:
            chart=Chart("T8",geom.g,structure,geom.blocks)
            warm=np.clip(dense_coordinates(selected),chart.lower,chart.upper)
            profile=BatchProfile(chart,gate,*stack,support)
            budget=spec["native_budgets"] if cell.get("native") else spec["warm_budgets"]
            params,diagnostics=search(profile,warm,budget,checkpoint/f"H2-{cell['id']}-{cap}-{c.seed}-T8.json")
            dense=chart(tensor(params)).detach().numpy()
            safe=independent.check(dense,"validation")
            diagnostics["independent_resource_check"]=safe
            if safe["passed"]:
                methods["H2_T8"]=(dense,"H2-T8")
                if profile.evaluate(params,gradients=False)["objective"] <= closed_mse(
                       selected,*stack,support_groups(support))[0]:
                    selected,index=dense,"H2-T8"
            else:
                diagnostics["native_primary_policy"]="fallback to fixed SER baseline after independent resource failure"
        methods["H2"]=(selected,index)
        diagnostics["design_ns"]=perf_counter_ns()-start
    if cell.get("native") and cap=="R5":
        # Intent-to-treat includes independently infeasible dense proposals
        # as an explicit fallback rather than deleting difficult channels.
        methods["T8_screened_policy"]=methods.get("H2_T8",fixed_ser)
    results,assets={},{}
    for method,(g,candidate) in methods.items():
        metrics,b,a=point_score(c,g,support,words,noise,geom,observed=method=="H3")
        assets[method]=g,b,a,candidate
        results[method]=metrics | {"candidate":candidate}
    cases={}
    complete_pair=cell.get("native") and cap=="R5"
    if complete_pair or (i==0 and cap in spec["advanced_receivers"]):
        kept={name:value for name,value in assets.items()
              if name!="H2_T8" and (name!="Fixed_ser_control" or complete_pair)}
        evidence(output,results,kept,c,words,noise,geom,structure,v3,signature,cell["id"],cap,cases)
    row={"seed":c.seed,"receiver":cap,"observations":sum(map(len,support)),"lookahead_symbols":
         support_latency(support,structure.active),"metrics":results,"channel_features":c.meta,
         "paired_cases":cases.get(str(c.seed),{}),"optimization":diagnostics,
         "instant_policy_analytical_mse_exceeds_H1":
             "H2" in results and results["H2"]["decomposition"]["total_mse"] >
                 results["H1"]["decomposition"]["total_mse"]+1e-10}
    save_json(cache,row)
    return row


def plots(output,cfg,maps,cross):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names={"map_fixed_gain":"CP to H0","map_statistical_gain":"H0 to H1",
           "map_instantaneous_gain":"H1 to H2","map_observation_penalty":"H3 penalty relative to H1"}
    for name,title in names.items():
        values=maps[name]["cells"]
        observed=[r["gain"]["ser"]["mean"]*100 for r in values if r["computed"]]
        if not observed:
            continue
        bound=max(.2,max(map(abs,observed)))
        fig,ax=plt.subplots(figsize=(9,4))
        axes=maps[name]["scenario_ids"]
        caps=maps[name]["receivers"]
        grid=np.full((len(caps),len(axes)),np.nan)
        for item in values:
            if item["computed"]:
                grid[caps.index(item["receiver"]),axes.index(item["scenario_id"])]=100*item["gain"]["ser"]["mean"]
        image=ax.imshow(np.ma.masked_invalid(grid),vmin=-bound,vmax=bound,cmap="RdBu",aspect="auto")
        ax.set_xticks(range(len(axes)),axes,rotation=30,ha="right")
        ax.set_yticks(range(len(caps)),caps)
        ax.set_title(title)
        ax.set_xlabel("Frozen representative channel/SNR cell")
        fig.colorbar(image,ax=ax,label="Paired mean SER difference (percentage points)")
        fig.tight_layout()
        fig.savefig(output/f"{name}.png",dpi=160)
        plt.close(fig)
    if cross:
        fig,axes=plt.subplots(2,3,figsize=(12,8),sharex=True,sharey=True,layout="constrained")
        vmax=max(max(max(row) for row in record["mean_ser"]) for record in cross)
        for ax, record in zip(axes.flat,cross):
            image=ax.imshow(100*np.array(record["mean_ser"]),vmin=0,vmax=100*vmax,cmap="viridis",aspect="auto")
            caps=record["receivers"]
            ax.set_xticks(range(len(caps)),caps)
            ax.set_yticks(range(len(caps)),caps)
            ax.set_title(record["scenario_id"])
        fig.supxlabel("Receiver with refitted equalizer")
        fig.supylabel("Receiver used to optimize transmit waveform")
        fig.colorbar(image,ax=axes,label="Mean SER (%)")
        fig.savefig(output/"map_cross_receiver.png",dpi=160)
        plt.close(fig)


def combine_maps(spec,cfg,summary,output):
    directions={"map_fixed_gain":("CP","H0"),"map_statistical_gain":("H0","H1"),
                "map_instantaneous_gain":("H1","H2"),"map_observation_penalty":("H3","H1")}
    caps=spec["capped_receivers"]
    axes=[c["id"] for c in spec["representative_cells"]]
    mapped=[]
    for name,(a,b) in directions.items():
        entries=[]
        extra=[]
        for cell in spec["representative_cells"]:
            label=cell["id"]
            for cap in caps:
                record=summary.get(label,{}).get(cap,{})
                stat=record.get(f"{a}_minus_{b}")
                entries.append({"scenario_id":label,"receiver":cap,"computed":bool(stat and stat.get("draws")),
                                "statistical_cell":cell,"gain":stat})
        for delay in cfg["delay"]:
            for doppler in cfg["doppler"]:
                for snr in cfg["snr_db"]:
                    same=[r for r in entries if (r["statistical_cell"].get("delay"),
                             r["statistical_cell"].get("doppler"),r["statistical_cell"]["snr_db"])==(delay,doppler,snr)]
                    extra.extend(same or [{"scenario_id":None,"receiver":cap,"computed":False,
                                           "statistical_cell":{"delay":delay,"doppler":doppler,"snr_db":snr}}
                                          for cap in caps])
        artifact={"scenario_ids":axes,"receivers":caps,"definition":f"{a} minus {b} on paired words and noise",
                  "scope":"representative cells; omitted coordinates retained in full physical grid mask",
                  "cells":entries,"full_mechanism_grid":extra}
        save_json(output/f"{name}.json",artifact)
        mapped.append((name,artifact))
    return dict(mapped)


def cross_receiver(cells, record, h1, supports, geom, spec):
    independent=spec["independent_bootstrap"]
    labels=list(supports)
    all_cells=[]
    for cell in cells:
        rows=[]
        samples=record[cell["id"]]["evaluation"]
        for c in samples:
            words,noise,_=trial(geom,c.seed,cell["snr_db"],spec["score_words"])
            row={"seed":c.seed,"metrics":[]}
            for tx_cap in labels:
                chosen,tx,_,_,_=h1[cell["id"]][tx_cap]
                row["metrics"].append([point_score(c,tx,support,words,noise,geom)[0]["ser"]
                                       for support in supports.values()])
            rows.append(row)
        vals=np.array([v["metrics"] for v in rows])
        ix=np.random.default_rng(independent["seed"]).integers(0,len(vals),(independent["draws"],len(vals)))
        cis=np.quantile(vals[ix].mean(axis=1),[.025,.975],axis=0)
        all_cells.append({"scenario_id":cell["id"],"receivers":labels,"mean_ser":vals.mean(axis=0).tolist(),
                          "ci95":cis.tolist(),"by_channel":rows,
                          "selection":"H1 waveform optimized for the row receiver; equalizer refitted for the column"})
    return all_cells


def run(protocol,output,workers,worker,skip_classical=False,native_only=False):
    spec,cfg,geom,upstream,v3,structure,resources,calibration,independent,gate,checkpoint,signature=configure(
        protocol,output,skip_classical)
    settings=spec["independent_bootstrap"]
    cells=spec["representative_cells"]
    if native_only:
        cells=[c for c in cells if c.get("native")]
    if native_only:
        checkpoint=checkpoint/"native_only"
        checkpoint.mkdir(parents=True,exist_ok=True)
    caps=list(spec["capped_receivers"])
    supports={cap:receiver_support(geom.blocks,geom.active,cap) for cap in caps}
    bank,rejections,closure=candidate_bank(geom,structure,v3,resources,independent,skip_classical)
    records={}
    for cell in cells:
        print("Draw",cell["id"],flush=True)
        records[cell["id"]]={split:cell_channels(cell,split,cfg,geom,upstream,v3,structure,worker,checkpoint,workers)
                             for split in ("development","evaluation")}
    dev=[c for cell in cells for c in records[cell["id"]]["development"]]
    weights=np.concatenate([np.repeat(spec["pool_weights"][spec["representative_cells"].index(cell)]/
                                      len(records[cell["id"]]["development"]),len(records[cell["id"]]["development"]))
                            for cell in cells])
    h0,h1,summary,details,fixed_controls={}, {}, {}, {}, {}
    meta={"protocol":spec,"config_sha256":signature,"v3_repository_base":BASELINE,"bank":list(bank),
          "excluded_by_resource_challenge":rejections,"cp_closure":closure,
          "draw_counts":{k:{m:len(q) for m,q in v.items()} for k,v in records.items()},
          "weight_by_pooled_development_channel":weights.tolist(),"selection_objective":"analytical linear receiver-profile MSE",
          "native_exploration_minus_q4":native_only}
    for cap,support in supports.items():
        print("H0",cap,flush=True)
        h0[cap]=select_hypothesis("H0",cap,bank,geom,structure,support,dev,gate,independent,spec,
                                 checkpoint,use_dense=cap in spec["advanced_receivers"],weights=weights)
        fixed=global_ser_control(dev,support,bank,spec,geom,weights)
        fixed_controls[cap]=(bank[fixed],fixed)
    for cell in sorted(cells,key=lambda value: not value.get("native")):
        cid=cell["id"]
        h1[cid],summary[cid],details[cid]={},{},{}
        for cap,support in supports.items():
            print("H1/H2",cid,cap,flush=True)
            group=records[cid]
            pair=select_for_cell(cell,cap,support,geom,structure,group["development"],bank,h0[cap],gate,
                                 independent,spec,checkpoint)
            h1[cid][cap]=pair["H1"]
            hx=pair["H1"]
            settings.setdefault("min_effect_absolute_ser",.002)
            rows=[]
            for i,c in enumerate(group["evaluation"]):
                rows.append(one_policy(cell,cap,i,c,support,geom,structure,spec,v3,h0[cap],hx,fixed_controls[cap],
                                       gate,independent,output,checkpoint,signature))
            comparisons=[("CP","H0"),("H0","H1"),("H1","H2"),("CP","H2")]
            if cell.get("native"):
                comparisons += [("H3","H1")]
                if cap=="R5":
                    comparisons += [("Fixed_ser_control","T8_screened_policy"),("CP","T8_screened_policy")]
            summary[cid][cap]={f"{a}_minus_{b}":paired(rows,a,b,settings) for a,b in comparisons}
            detail={"H0":{"winner":h0[cap][0],"trace":h0[cap][2]},
                    "H1":{"winner":hx[0],"trace":hx[2]},"Fixed_ser_control":fixed_controls[cap][1],
                    "statistical_cell":cell,"rows":rows}
            details[cid][cap]=detail
            save_json(output/"optimization_row_reports"/f"{cid}-{cap}.json",{"metadata":meta,**detail})
            save_json(output/("optimization_native_t8.json" if native_only else "optimization_headroom.json"),
                      {"metadata":meta,"summary":summary,"completed_cells":{k:list(v) for k,v in details.items()}})
    results_name="optimization_native_t8.json" if native_only else "optimization_headroom.json"
    save_json(output/results_name,{"metadata":meta,"summary":summary,
                                   "completed_cells":{k:list(v) for k,v in details.items()}})
    if not native_only:
        cross=cross_receiver(cells,records,h1,supports,geom,spec)
        save_json(output/"map_cross_receiver.json",{"metadata":meta,"cells":cross})
        saved=combine_maps(spec,cfg,summary,output)
        plots(output,cfg,saved,cross)
        fractions=[]
        for cell in cells:
            for cap,support in supports.items():
                group=details[cell["id"]][cap]["rows"]
                names=list(group[0]["metrics"])
                for method in names:
                    scored=[r["metrics"][method] for r in group if method in r["metrics"]]
                    fractions.append({"scenario_id":cell["id"],"receiver":cap,"method":method,"scored_channels":len(scored),
                           "analysis_plus_equalizer_mac":int(geom.fft*geom.blocks*np.log2(geom.fft)/2+sum(map(len,support))),
                           "equalizer_mac":sum(map(len,support)),
                           "worst_case_tx_mac":geom.g.size if method!="CP" else int(geom.fft*geom.blocks*np.log2(geom.fft)/2),
                           "rx_observation_buffer_words":max(map(len,support)),
                           "rx_lookahead_blocks":support_latency(support,structure.active),
                           "mean_ser":float(np.mean([r["ser"] for r in scored]))})
        save_json(output/"pareto_performance_complexity.json",{"cost_scope":"analytic complex MAC proxy and storage support; excludes synchronization, profile fitting and hardware latency",
                                                               "points":fractions})
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol",type=Path,default=CONFIG)
    parser.add_argument("--output",type=Path,default=ROOT)
    parser.add_argument("--worker",type=Path,default=WORKER)
    parser.add_argument("--workers",type=int,default=2)
    parser.add_argument("--native-only",action="store_true")
    parser.add_argument("--skip-classical",action="store_true")
    args=parser.parse_args()
    if args.workers<1:
        parser.error("--workers must be positive")
    torch.set_num_threads(1)
    run(args.protocol,args.output,args.workers,args.worker,args.skip_classical,args.native_only)


if __name__=="__main__":
    main()
