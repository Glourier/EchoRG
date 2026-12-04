# EchoRG: Anatomy-Aware Echo Interpretation and Grounded Report Generation

[![arXiv](https://img.shields.io/badge/arXiv-2612.04843-b31b1b.svg)](https://arxiv.org/abs/2612.04843)

Official repository of the paper
"[EchoRG: Anatomy-Aware Echo Interpretation and Grounded Report Generation](https://arxiv.org/abs/2612.04843)".

## Abstract

Echocardiography (cardiac ultrasound, echo) is central to assessing cardiac structure and function. Interpreting an
echo study is complex and labor-intensive, as it requires integrating 50–100 videos and still images acquired from
different views and modalities, extracting hundreds of clinical findings, and writing a comprehensive clinical
report. Automating this process could reduce clinician workload, but existing approaches either predict a limited
set of findings or generate free-text reports directly from visual features, without an explicit interface for
verifying clinical claims. We present **EchoRG**, an anatomy-aware framework for multi-view echocardiographic
interpretation and findings-grounded report generation. EchoRG represents a study as a collection of heterogeneous
visual files and uses learnable anatomical structure tokens with a soft view–anatomy prior to aggregate relevant
evidence across views. It predicts 604 fine-grained clinical findings, an order of magnitude more than existing
echocardiography models, and conditions report generation on these predictions. On 10,351 in-house studies, EchoRG
achieves the highest AUROC on 23 of the 24 binary findings shared with echo-specific models and the lowest error on
all 11 shared measurements, while other vision-language models remain near chance (mean AUROC ≤ 0.60 vs. 0.85 over
170 findings). On 7,073 external MIMIC-IV-Echo studies, EchoRG achieves the highest mean AUROC on shared findings.
These results demonstrate EchoRG's potential for comprehensive and clinically interpretable echocardiographic
analysis.

## Repository contents

This repository currently contains the evaluation code of the paper and its finding taxonomy:

- `resources/`: the 604 findings, the relations between them and their clinical priorities.
- `eval_reports/`: two claim-level metrics for generated echocardiography reports.
  - **Report-Report Fidelity (RRF)** compares a generated report with the reference report.
  - **Findings-Report Consistency (FRC)** compares a generated report with the findings given to the report writer.
- `eval_findings/`: finding prediction on MIMIC-IV-Echo, scored against its structured reports.

The metrics apply to the reports of any model.

## Install

Python 3.10 or later.

```
pip install -r requirements.txt
```

## Report metrics

```
eval_reports/
  claims.py   step 1: an LLM judge splits each report into claims (finding, polarity, value)
  rrf.py      step 2: RRF, generated report against reference report
  frc.py      step 2: FRC, generated report against writer input
```

**Input.** A run folder with

- `study_ids.txt`, one study per line;
- `reports_generated/generated_report_<study>.txt`, the generated reports;
- `reports_gt/gt_report_<study>.txt`, the reference reports (RRF only);
- `structured_fields_pred/fields_pred_<study>.txt`, the findings given to the writer as a JSON object (FRC only).

A report is a JSON object that maps the report sections of `resources/section_mapping.json` to text.

**Step 1: extract claims.** The judge runs locally with vLLM and greedy decoding. The paper uses three judges:
`Qwen/Qwen3.8-27B`, `meta-llama/Llama-3.3-70B-Instruct` and `google/medgemma-27b-text-it`.

```
python eval_reports/claims.py --run_dir <dir> --judge Qwen/Qwen3.8-27B
```

**Step 2: score.** Both scripts are deterministic and need no GPU.

```
python eval_reports/rrf.py --run_dir <dir> --judge Qwen/Qwen3.8-27B
python eval_reports/frc.py --run_dir <dir> --judge Qwen/Qwen3.8-27B
```

**Output.** Under `outputs/<judge>/` (set `ECHORG_ROOT` to change the location):

| File | Content |
|---|---|
| `claims/<run>/<study>.json`, `claims/_reference/<study>.json` | extracted claims |
| `rrf/<run>.json` | RRF is `RRF_weighted_f1`, with precision, recall, error rates and omission rate |
| `frc/<run>.json` | FRC is `FRC_weighted_f1`; the `FRC_binary_*` keys use the binary findings of the input only |
| `rrf/<run>_claims.csv`, `frc/<run>_claims.csv` | one row per scored claim, with its category and weight |

**How a claim is scored.** A generated claim is matched to the target by finding, polarity and, for a measurement,
value (within 10%, or 5 points for percentages and mmHg). Precision is the weighted share of generated claims that
the target supports. Recall gives a target claim full credit when the report states it and half credit for the
adjacent grade of the same lesion. Each claim is weighted by the clinical priority of its finding and the severity
of its grade.

## Finding taxonomy

The metrics read three files in `resources/`. Replace them to score reports against another taxonomy.

| File | Content |
|---|---|
| `findings.csv` | the 604 findings of EchoRG: `task, task_type, section, display_name, phrase, unit, in_report` |
| `finding_implications.json` | relations between findings, see below |
| `finding_priority.csv` | `task_name, clinician_priority` (1 high, 2 medium, 3 low, 4 not prioritized), assigned by a cardiologist |

The metrics use the 599 findings that a report can state (`in_report = 1`). The other five are sex, age, heart rate
and systolic and diastolic blood pressure.

`finding_implications.json` has four keys. A name that starts with `v:` is a group of findings.

- `virtual_nodes`: `{"v:<group>": [members]}`, where a member is a finding or another group.
- `implications`: `[[finding, implied finding], ...]`, for example mild aortic stenosis implies aortic stenosis.
- `exclusive_groups`: `{"v:<group>": [members]}`, of which at most one can be present.
- `ordinal_groups`: `{"v:<group>": [members]}`, the grades of one lesion in increasing order.

## Finding prediction on MIMIC-IV-Echo

MIMIC-IV-Echo is available from PhysioNet under its data use agreement. The script builds labels from the structured
reports (`structured-measurement.csv.gz`) and scores the study-level predictions of any model.

```
python eval_findings/mimic_iv_echo.py --mimic_dir <mimic-iv-echo/1.0.1> --preds preds.csv --out_dir <dir>
```

- **Input:** a CSV with a column `study_id`, one column per binary finding (a score, higher means more likely
  present) and one column per measurement. The column names are `BINARY` and `MEASUREMENTS` at the top of the
  script, and missing columns are skipped. Building the labels needs about 20 GB of memory.
- **Output:** `binary.csv` (AUROC with a 95% patient-level bootstrap interval, AP), `measurements.csv` (MAE, R^2)
  and `labels_all_studies.csv`.

## Citation

```bibtex
@article{ge2026echorg,
  title   = {{EchoRG}: Anatomy-Aware Echo Interpretation and Grounded Report Generation},
  author  = {Ge, Yuyan and Kinfu, Kaleab A. and Haeffele, Benjamin D. and Sarmiento Bustamante, Mateo and
             Tavolinejad, Hamed and Chirinos, Julio A. and Vidal, Ren{\'e}},
  journal = {arXiv preprint arXiv:2612.04843},
  year    = {2026}
}
```

## License

[CC BY-NC 4.0](LICENSE), noncommercial use only.
