"""Findings-Report Consistency (FRC): agreement of a generated report with the findings given to the report writer.

The matching is the same as for RRF, with the writer input in place of the reference report, so no reference report
is needed. FRC is the weighted F1 (key FRC_weighted_f1). The keys FRC_binary_* use the binary findings of the input
only, since reports rarely restate every measurement. Extract the claims of the generated reports first with
claims.py (--skip_reference is enough).

    python eval_reports/frc.py --run_dir <dir> --judge Qwen/Qwen3.8-27B
"""
import os
import json
import argparse

import pandas as pd

import claims as C


def fields_as_claims(fields):
    """Writer input -> claims: binary findings are ints (1 = present, 0 = not given), measurements floats."""
    return [{'finding': k, 'polarity': 'present', 'value': None if isinstance(v, int) else v}
            for k, v in fields.items() if not (isinstance(v, int) and v == 0)]


def main():
    args = C.add_run_args(argparse.ArgumentParser(description=__doc__.split("\n")[0])).parse_args()
    q = C.load_taxonomy()
    m = C.Matcher(q, C.load_constraints())
    binary = q[q.task_type == 'binary'].task.tolist()
    root, name = C.judge_dir(args.judge), C.run_name(args)
    rows, rows_bin = [], []
    for sid in C.study_ids(args):
        gp = f"{root}/claims/{name}/{sid}.json"
        fp = os.path.join(args.run_dir, 'structured_fields_pred', f"fields_pred_{sid}.txt")
        if not (os.path.exists(gp) and os.path.exists(fp)):
            continue
        gen, fields = json.load(open(gp)), json.load(open(fp))
        if not all(isinstance(fields.get(t, 0), int) for t in binary):    # discrete input only, not probabilities
            continue
        rows += [{**x, 'study_id': sid} for x in m.score(gen, fields_as_claims(fields))]
        rows_bin += [{**x, 'study_id': sid} for x in m.score(
            gen, fields_as_claims({t: v for t, v in fields.items() if t in binary}))]
    df = pd.DataFrame(rows)
    res = {'run': name, 'judge': args.judge, 'n_studies': int(df.study_id.nunique()), 'run_dir': args.run_dir,
           **{f'FRC_{k}': v for k, v in C.summarise(df).items()},
           **{f'FRC_binary_{k}': v for k, v in C.summarise(pd.DataFrame(rows_bin)).items()}}
    os.makedirs(f"{root}/frc", exist_ok=True)
    df.to_csv(f"{root}/frc/{name}_claims.csv", index=False)
    json.dump(res, open(f"{root}/frc/{name}.json", 'w'), indent=1)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main()
