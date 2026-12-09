"""Paired sensitivity to one-cell q label errors in the frozen window map."""

import itertools
import json
from pathlib import Path

import numpy as np

from ntn_v2.baselines import receiver_support
from .physical_grid import draw, geometry, seed_for, trial
from .window_mapping import GRID, PROTOCOL, WindowFamily, score_waveform

ROOT=Path("results/ntn_v4")


def main():
    config=json.loads(GRID.read_text())
    spec=json.loads(PROTOCOL.read_text())
    prior=json.loads((ROOT/"window_mapping.json").read_text())
    geom=geometry(config)
    family=WindowFamily(geom,spec)
    support=receiver_support(geom.blocks,geom.active,spec["receiver"])
    all_points=list(itertools.product(config["delay"],config["doppler"]))
    width=len(config["doppler"])
    rows=[]
    # Inward one-step errors at endpoints prevent silently creating extrapolation cases.
    for site in prior["fit_geometry"]["held_out_q"]:
        i,j=divmod(site,width)
        neighbors={
            "correct_label":site,
            "delay_one_bin":(i+1 if i<len(config["delay"])-1 else i-1)*width+j,
            "doppler_one_bin":i*width+(j+1 if j<width-1 else j-1),
            "fixed":site,
        }
        choices={key:family.matrix(prior["alphas"]["H0_all_q" if key=="fixed" else "multilinear"][idx])
                 for key,idx in neighbors.items()}
        for idx in range(config["draws"]["evaluation"]):
            seed=seed_for(config,site,"evaluation",idx)
            h=draw(geom,*all_points[site],seed)
            x,raw,variance=trial(geom,seed,spec["snr_db"],spec["words_per_draw"])
            scores={key:score_waveform(g,h,x,raw,variance,support)[0] for key,g in choices.items()}
            rows.append(dict(seed=seed,cell=site,delivered_labels=neighbors,scores=scores))
    rng=np.random.default_rng(1777600)
    by_cell={site:[r for r in rows if r["cell"]==site] for site in prior["fit_geometry"]["held_out_q"]}
    count=config["draws"]["evaluation"]
    index=rng.integers(0,count,(len(by_cell),5000,count))
    summaries={}
    for key in ("delay_one_bin","doppler_one_bin","fixed"):
        delta=np.array([[r["scores"][key]["ser"]-r["scores"]["correct_label"]["ser"]
                         for r in cell] for cell in by_cell.values()])
        boot=delta[np.arange(len(by_cell))[:,None,None],index].mean(axis=(0,2))
        summaries[key]={"increase_vs_correct_label":float(delta.mean()),
                        "paired_95_interval":np.quantile(boot,[.025,.975]).tolist()}
    output=dict(scope="Deterministic one-cell label errors, perfect RX CSI keeps estimator separate.",
                sampling_unit="physical channel within a frozen held-out q grid",rows=rows,summary=summaries)
    (ROOT/"h3_q_error.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    print(summaries,flush=True)


if __name__=="__main__":
    main()
