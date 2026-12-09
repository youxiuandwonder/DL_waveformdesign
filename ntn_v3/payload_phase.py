"""Matched pilot-resource comparison of causal payload common-phase correction."""

import json
from pathlib import Path

import numpy as np

from audit.evidence import write_case
from audit.independent_reference import load_case

ROOT = Path("results/ntn_v3")
OUTPUT = ROOT/"payload_phase"


def sign_errors(z,x):
    re = np.signbit(z.real)!=np.signbit(x.real)
    im = np.signbit(z.imag)!=np.signbit(x.imag)
    return re,im


def check(path):
    data, meta = load_case(path)
    a,c,g,h,left,y,n,x,layout = (data[key] for key in (
        "A","Cn","G","H_true","left_est","y","n","x","symbol_index"))
    pilot_frequencies = {-3,3}
    pilots = np.isin(data["frequency_index"],sorted(pilot_frequencies))
    limits = np.unique(layout)
    if not all(np.count_nonzero((layout==i)&pilots)==2 for i in limits):
        raise ValueError("Expected two reserved known pilot carriers per block")
    model = left@g
    power = model@model.conj().T + c.item()*(a@a.conj().T)
    b = np.zeros_like(data["B"])
    for i in limits:
        indices = np.flatnonzero(layout==i)
        corner = model[np.ix_(indices,indices)]
        b[np.ix_(indices,indices)] = np.linalg.solve(power[np.ix_(indices,indices)],corner).conj().T
    truth = b@a@h@g
    z = (y@a.T)@b.T
    corrected = z.copy()
    shift = np.zeros(z.shape)
    for i in limits:
        indices = layout==i
        k = indices & pilots
        correlation = np.sum(z[:,k]*x[:,k].conj(),axis=1)
        angle = np.angle(correlation)
        shift[:,indices] = angle[:,None]
        corrected[:,indices] *= np.exp(-1j*angle[:,None])
    phase_truth = np.angle(np.diag(truth))
    oracle = z*np.exp(-1j*phase_truth[None,:])

    def score(values, variable):
        real, imag = sign_errors(values[:,variable],x[:,variable])
        return float((real|imag).mean())

    out = {"seed":meta["seeds"]["channel"],"case_id":meta["case_id"],
           "pilot_carriers":sorted(pilot_frequencies),
           "pilot_fraction":float(pilots.mean()),"compared_decisions":int(x[:,~pilots].size),
           "baseline_data_ser":score(z,~pilots),"paired_payload_tracking_data_ser":score(corrected,~pilots),
           "diagonal_phase_oracle_data_ser":score(oracle,~pilots)}
    errors = np.asarray(sign_errors(z[:,~pilots],x[:,~pilots])).any(axis=0).sum(axis=1)
    follow = np.asarray(sign_errors(corrected[:,~pilots],x[:,~pilots])).any(axis=0).sum(axis=1)
    j = int(np.argmax(abs(errors-follow)))
    realized_b = b*np.exp(-1j*shift[j,:,None])
    actual = (y[j:j+1]@a.T)@realized_b.T
    re,im = sign_errors(actual,x[j:j+1])
    key = path.stem+"-payload-cpe"
    write_case(OUTPUT/"cases"/f"{key}.npz",
               {**meta,"case_id":key,"generation_command":"python -m ntn_v3.payload_phase",
                "csi":{"matched_R2":"same symbol FFT only; known current symbol pilots",
                       "input_archive":path.name,"selected_word":j,
                       "equalizer_mse_interpretation":"realized data-dependent phase correction"},
                "resources":{**meta["resources"],"reserved_pilot_subcarriers_per_symbol":2},
                "original_metrics":{"ser":float((re|im).mean()),"ber":float((re.mean()+im.mean())/2),
                                    "mse":float(np.mean(abs(actual-x[j:j+1])**2))},
                "data_only_score":out},H_true=h,left_est=left,G=g,A=a,B=realized_b,Cn=c,x=x[j:j+1],
               n=n[j:j+1],y=y[j:j+1],x_hat=actual,K_eff=realized_b@a@h@g,
               symbol_index=layout,frequency_index=data["frequency_index"])
    return out


def main():
    available = sorted((ROOT/"cases").glob("tracking-*-joint_frequency_wiener_robust.npz"))
    if not available:
        raise ValueError("Complete the causal preamble tracking study first")
    rows = [check(path) for path in available]
    metrics=("baseline_data_ser","paired_payload_tracking_data_ser","diagonal_phase_oracle_data_ser")
    means = {family:{metric:float(np.mean([r[metric] for r in rows if f"-{family}-" in r["case_id"]]))
                     for metric in metrics} for family in ("native","synthetic")}
    output = {"minimum_resource_use":"2 of 8 active subcarriers per OFDM symbol in all comparisons",
              "scope":"Selected channel per preregistered cell, descriptive paired diagnostic",
              "rows":rows,"means":means}
    (OUTPUT/"results.json").write_text(json.dumps(output,indent=2,allow_nan=False)+"\n")
    print(json.dumps(means),flush=True)


if __name__=="__main__":
    main()
