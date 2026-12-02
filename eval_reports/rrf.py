"""Report-Report Fidelity (RRF): agreement of the clinical content of a generated report with the reference report.

Precision is the weighted share of generated claims that the reference supports. Recall gives a reference claim
full credit when the generated report states it and half credit for the adjacent grade of the same lesion. RRF is
their harmonic mean (key RRF_weighted_f1). Extract the claims first with claims.py.

    python eval_reports/rrf.py --run_dir <dir> --judge Qwen/Qwen3.8-27B
"""
import os
import json
import argparse

import numpy as np
import pandas as pd

import claims as C


def main():
    args = C.add_run_args(argparse.ArgumentParser(description=__doc__.split("\n")[0])).parse_args()
    m = C.Matcher(C.load_taxonomy(), C.load_constraints())
    root, name = C.judge_dir(args.judge), C.run_name(args)
    rows, other = [], []
    for sid in C.study_ids(args):
        gp, rp = f"{root}/claims/{name}/{sid}.json", f"{root}/claims/_reference/{sid}.json"
        if not (os.path.exists(gp) and os.path.exists(rp)):
            continue
        gen, ref = json.load(open(gp)), json.load(open(rp))
        other.append(np.mean([c.get('finding') == 'other' for c in gen]) if gen else np.nan)
        rows += [{**x, 'study_id': sid} for x in m.score(gen, ref)]
    df = pd.DataFrame(rows)
    res = {'run': name, 'judge': args.judge, 'n_studies': int(df.study_id.nunique()), 'run_dir': args.run_dir,
           'other_claim_share': float(np.nanmean(other)), **{f'RRF_{k}': v for k, v in C.summarise(df).items()}}
    os.makedirs(f"{root}/rrf", exist_ok=True)
    df.to_csv(f"{root}/rrf/{name}_claims.csv", index=False)
    json.dump(res, open(f"{root}/rrf/{name}.json", 'w'), indent=1)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()
