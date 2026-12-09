"""Cross-fitted compact controls for the fresh V4 CH6 confirmation (CPU)."""
import argparse
import json
from hashlib import sha256
from pathlib import Path
import numpy as np

from audit.independent_reference import load_case, verify_case
from ntn_v2.metrics import qpsk
from .operator_structure import dictionaries, flat, global_align, matched, matrix, normalize, resource_factory, score
from .waveforms import two_frame_resources

ROOT = Path("results/ntn_v4")
SOURCE = ROOT / "optimization_continuity_confirm"
PROTOCOL = Path("configs/ntn_v4/oracle_compact.json")
OUT = ROOT / "oracle_compact_comparison.json"

def digest(p):
    return sha256(p.read_bytes()).hexdigest()

def features(d):
    h = d["H_true"]
    lag = np.arange(h.shape[0])[:,None] - np.arange(h.shape[1])
    e = np.abs(h)**2
    # Instantaneous channel proxies, not feedback-ready slow statistics.
    delay = np.sqrt(np.sum(e * lag**2) / np.sum(e))
    temporal = np.linalg.norm(h[1:,1:] - h[:-1,:-1]) / np.linalg.norm(h)
    return np.array([delay, temporal])

def errors(g,data,k):
    fit,(b,raw,_,_) = score(g,data,"R5",rx_rank=k)
    # Independent multiplication order, integer hard-decision parity in every cell.
    signal = np.einsum("ij,bj->bi", data["H_true"] @ g, data["x"])
    estimate = np.einsum("ij,bj->bi", b @ data["A"], signal + data["n"])
    x = data["x"]
    # Explicit parentheses around both comparisons, for exact bitwise OR.
    n = int(np.count_nonzero(((estimate.real >= 0) != (x.real >= 0)) |
                             ((estimate.imag >= 0) != (x.imag >= 0))))
    if n != fit["symbol_errors"] or x.size != fit["symbols"]:
        raise ValueError("Independent score mismatch")
    return [n,int(x.size)]

def run(bundle=None, output=OUT):
    cfg=json.loads(PROTOCOL.read_text())
    old=json.loads(((bundle/"diagnostics" if bundle else SOURCE)/"confirmation.json").read_text())
    raw_root=(bundle/"cases"/"v4-new-native-resource-continuity" if bundle else SOURCE/"cases")
    manifest=json.loads((bundle/"manifest.json").read_text())["files"] if bundle else None
    cases=[]
    for index,seed in enumerate(old["seeds"]):
        paths={k:raw_root/f"{seed}-{k}.npz" for k in ["CP","fixed","continuity"]}
        board=None if bundle else json.loads((SOURCE/"shards"/f"{seed}.json").read_text())
        hashes={}
        for k,p in paths.items():
            raw,side=digest(p),digest(p.with_suffix(".json"))
            if bundle:
                expected=(manifest[p.relative_to(bundle).as_posix()],
                          manifest[p.with_suffix(".json").relative_to(bundle).as_posix()])
            else:
                record=board["cases"][k]
                expected=(record["sha256"],record["sidecar_sha256"])
            if (raw,side)!=expected:
                raise ValueError(f"Archived case hash mismatch: {p}")
            hashes[k]=[raw,side]
            n=verify_case(p)["decisions"]["symbol_errors"]
            if n!=old["all_symbol_error_counts"][k][index]:
                raise ValueError(f"Source replay score mismatch: {p}")
        teacher_sidecar=json.loads(paths["continuity"].with_suffix(".json").read_text())
        if not teacher_sidecar["resources"]["held_passed"]:
            raise ValueError("Fresh teacher was not feasible")
        base,teacher,_=matched(paths["CP"],paths["continuity"])
        matched(paths["CP"],paths["fixed"])
        fixed,_=load_case(paths["fixed"])
        cases.append((seed,base,teacher["G"],fixed["G"],hashes))
    g0=cases[0][1]["G"]
    if len(cases)!=24 or any(not np.array_equal(c[1]["G"],g0) for c in cases):
        raise ValueError("Unexpected confirmation set")
    base_check=resource_factory(g0,cfg)
    seed=cfg["held_resource_seed"]
    xv=qpsk(seed,cfg["held_resource_words"],g0.shape[1])
    yv=qpsk(seed+1,len(xv),xv.shape[1])
    ref=two_frame_resources(g0,xv,yv,4.5/16)
    cache={}
    def screen(g):
        tag=sha256(np.ascontiguousarray(g).tobytes()).hexdigest()
        if tag not in cache:
            primary=base_check(g)
            held=two_frame_resources(g,xv,yv,4.5/16)
            oob=held["total_oob_db"]-ref["total_oob_db"]
            papr=held["p99_frame_papr_db"]-ref["p99_frame_papr_db"]
            cache[tag]={"passed":bool(primary["feasible"] and oob<=cfg["oob_margin_db"] and papr<=cfg["papr_margin_db"]),
                        "held_oob_increase_db":float(oob),"held_papr_increase_db":float(papr)}
        return cache[tag]
    records=[]; anchors={}
    for held in (0,1):
        train=[z for z in cases if z[0]%2!=held]
        test=[z for z in cases if z[0]%2==held]
        train_g=[global_align(z[2],g0) for z in train]
        designs,_=dictionaries(g0,train_g)
        centered=np.array([flat(g-g0) for g in train_g])
        f=np.stack([features(z[1]) for z in train])
        mu=f.mean(axis=0); sigma=np.maximum(f.std(axis=0),1e-12)
        f=(f-mu)/sigma
        kernel=np.exp(-np.sum((f[:,None,:]-f[None,:,:])**2,axis=2)/2)
        ridge=np.linalg.solve(kernel+0.1*np.eye(len(train)),centered)
        for seed,data,target,fixed,hashes in test:
            cp={str(k):errors(g0,data,k) for k in cfg["rx_dims"]}
            fx={str(k):errors(fixed,data,k) for k in cfg["rx_dims"]}
            t8={str(k):errors(target,data,k) for k in cfg["rx_dims"]}
            for k, row in [("CP",cp),("fixed",fx),("continuity",t8)]:
                if row["32"][0]!=old["all_symbol_error_counts"][k][old["seeds"].index(seed)]:
                    raise ValueError("Full-rank receiver does not reproduce confirmation")
            anchors[str(seed)]={"source_sha256":hashes,"cp":cp,"fixed":fx,"teacher":t8}
            d2=np.sum((f-(features(data)-mu)/sigma)**2,axis=1)
            near=np.argsort(d2,kind="stable")[:3]
            w=1/np.maximum(d2[near],1e-12); w/=w.sum()
            controls={"projected_teacher":flat(global_align(target,g0)-g0),
                      "fold_constant":centered.mean(axis=0),
                      "three_neighbor_interpolation":w@centered[near],
                      "kernel_ridge":np.exp(-d2/2)@ridge}
            for basis,atoms in designs.items():
                for kt in cfg["tx_dims"]:
                    if kt>atoms.shape[1]:
                        continue
                    use=atoms[:,:kt]
                    for method,proposal in controls.items():
                        g=normalize(g0+matrix(use@(use.T@proposal),g0.shape),g0)
                        gate=screen(g)
                        row=cp if not gate["passed"] or kt==0 else {str(k):errors(g,data,k) for k in cfg["rx_dims"]}
                        records.append({"seed":seed,"basis":basis,"kt":kt,"method":method,
                                        "fallback":not gate["passed"],"resources":gate,"scores":row})
            print("verified seed",seed,flush=True)
    rng=np.random.default_rng(cfg["bootstrap_seed"])
    draws=rng.integers(0,len(cases),size=(20000,len(cases)))
    grouped={}
    for row in records:
        for kr, (n,total) in row["scores"].items():
            anchor=anchors[str(row["seed"])]
            fx=anchor["fixed"][kr][0]; teacher=anchor["teacher"][kr][0]
            full_fx=anchor["fixed"]["32"][0]; full_teacher=anchor["teacher"]["32"][0]
            key=(row["basis"],row["kt"],row["method"],int(kr))
            grouped.setdefault(key,[]).append(((fx-n)/total,(fx-teacher)/total,
                                     (full_fx-n)/total,(full_fx-full_teacher)/total,row["fallback"],n/total))
    summary=[]
    for key,value in sorted(grouped.items()):
        ar=np.asarray(value)
        lo,hi=np.quantile(ar[draws,0].mean(axis=1),[0.025,0.975])
        local,local_teacher,full,full_teacher,failure,ser=ar.mean(axis=0)
        summary.append(dict(basis=key[0],kt=key[1],method=key[2],kr=key[3],ser=float(ser),
                            gain_vs_rank_matched_fixed=float(local),pointwise_ci95=[float(lo),float(hi)],
                            matched_gain_retained=float(local/local_teacher) if local_teacher>0 else None,
                            full_reference_gain_retained=float(full/full_teacher),
                            resource_fallbacks=int(round(failure*len(cases)))))
    data=dict(scope="CH6 10 dB Oracle H, cross-fitted biases; no deployability inference",
              protocol=cfg,protocol_sha256=digest(PROTOCOL),records=records,anchors=anchors,summary=summary)
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp=output.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,allow_nan=False,indent=2)+"\n")
    tmp.replace(output)
    print(f"{len(records)} Tx cells, {len(records)*len(cfg['rx_dims'])} matched Tx/Rx scores",flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle",type=Path)
    parser.add_argument("--output",type=Path,default=OUT)
    args=parser.parse_args()
    run(args.bundle,args.output)
