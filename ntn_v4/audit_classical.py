"""Independently reconstruct saved standard-reference cases."""

import json
from pathlib import Path

from audit.independent_reference import verify_case


def main():
    root=Path("results/ntn_v4")
    cases=sorted((root/"classical_cases").glob("*.npz"))
    if len(cases)<8:
        raise ValueError("Classical archive is incomplete")
    results=[verify_case(p) for p in cases]
    out=root/"classical_verification.json"
    out.write_text(json.dumps(dict(verified=True,cases=results),indent=2,allow_nan=False)+"\n")
    print(len(results),"standard-reference raw cases verified",flush=True)


if __name__=="__main__":
    main()
