"""Replay joined-frame resource metrics from frozen native confirmation arrays."""

import json
from pathlib import Path

import numpy as np

from audit.independent_reference import load_case
from ntn_v2.metrics import qpsk
from .optimization_audit import continuous, exact_interval

ROOT=Path("results/ntn_v4/optimization_continuity_confirm")
CONFIG=Path("configs/ntn_v4/optimization_continuity_confirm.json")


def main():
    spec=json.loads(CONFIG.read_text())
    frozen=json.loads(Path(spec["source_optimization_protocol"]).read_text())
    grid=json.loads(Path(frozen["grid"]).read_text())
    blocks,fft,cp,active=(grid[k] for k in ("symbols","n_fft","n_cp","active_bins"))
    d=blocks*len(active)
    words=qpsk(spec["resource_evaluation_seed"],spec["resource_evaluation_words"],d)
    repeat=qpsk(1687400,8192,d)
    def measure(g,x):
        return np.array(continuous(g,x,fft+cp,blocks,max(map(abs,active)),fft)[:2])
    limits=np.array([spec["two_frame_max_p99_papr_db_increase"],spec["two_frame_max_oob_db_increase"]])
    rows=[]
    for seed in range(spec["channel_first_seed"],spec["channel_first_seed"]+spec["channel_count"]):
        saved=json.loads((ROOT/"shards"/f"{seed}.json").read_text())
        arrays={k:load_case(Path(v["path"]))[0] for k,v in saved["cases"].items()}
        baseline=arrays["CP"]["G"]
        held_base=measure(baseline,words)+limits
        repeat_base=measure(baseline,repeat)+limits
        recorded=saved["boundary_policy"]
        g=arrays["continuity"]["G"]
        measured=measure(g,words)-held_base
        if recorded["held_passed"]:
            np.testing.assert_allclose(measured,recorded["held_slacks_db"],atol=1e-12)
        elif recorded["realized_policy"]!="CP fallback" or np.max(abs(g-baseline))>1e-14:
            raise ValueError("Failed holdout did not use the preregistered CP fallback")
        np.testing.assert_allclose(np.linalg.norm(g),np.linalg.norm(baseline),atol=1e-12)
        fixed_held=measure(arrays["fixed"]["G"],words)-held_base
        new=measure(g,repeat)-repeat_base
        rows.append({"seed":seed,"held_slacks_db":measured.tolist(),"fixed_held_slacks_db":fixed_held.tolist(),
                     "challenge_slacks_db":new.tolist(),"challenge_pass":bool(max(new)<=0)})
    outcome=json.loads((ROOT/"confirmation.json").read_text())
    effects=np.asarray(outcome["contrasts"]["fixed"]["per_seed_gain"])
    status=np.array([r["challenge_pass"] for r in rows])
    # The challenge applies an adversarial fixed-baseline fallback.
    replacement=effects*status
    report={"fixed_passes_registered_resource_words":all(max(r["fixed_held_slacks_db"])<=0 for r in rows),
            "registered_resource_replayed":len(rows),"additional_challenge_passes":int(status.sum()),
            "additional_fallback_mean_gain":float(replacement.mean()),
            "additional_fallback_ci95":exact_interval(replacement,spec["bootstrap"]).tolist(),"seeds":rows}
    (ROOT/"independent_resource_audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print({k:v for k,v in report.items() if k!="seeds"})


if __name__=="__main__":
    main()
