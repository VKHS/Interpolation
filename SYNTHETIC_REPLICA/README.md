# SYNTHETIC replica of the tables job

**Everything in this folder is synthetic.** It is the output of `tables/dialdet_tables_arrhenius.sh` on synthetic candidates. No image, detector or annotation file stands behind it, no number is a result of the paper, and nothing is fitted to the paper. It shows the form of every file and that the thirteen stages fit together.

Made by `run_SYNTHETIC_replica.py` from Dial-Det commit `3957adb` with `upstream_overlay/` applied: sixteen settings, five encoder seeds, 512 commands, 73 minutes on two CPU cores. The job folder holds 53,269 files and 4.8 GB; this copy holds its text files as the rule in `FILES.json` says. Recorded paths start with `/SYNTHETIC/`, the folder of the run.

The log holds two passes: the complete run, and a resubmission that kept every finished run and wrote the tables, the ledger and the two zips again. The folder holds the files of the second pass.

## Where to look

| To see | Open |
|---|---|
| the stages and every command, as `tail -f` shows them | `logs/dialdet_tables_manual.out` |
| every table as the job prints it | `job/tables/TABLES.md`, and `job/tables/csv/`, `job/tables/latex/` |
| the values the tables are made from | `job/tables/tables.json` |
| one settings run: training, tuning, inference, evaluation, registration, diagnostics | `job/runs/crowdhuman_r50_fpn_focal/seed1/` |
| one row per audit image with certificate, workload, identity, budgets, oracles, corruption | `job/runs/crowdhuman_r50_fpn_focal/seed1/diagnostics/diagnostics.jsonl` |
| a cross-fitted setting: two halves and their union | `job/runs/coco_yolov8n/seed1/` |
| the ρ = 0 run and a retuned variant, both inference only | `job/runs/mechanisms/no_price/seed1/`, `job/runs/mechanisms/quadratic/seed1/` |
| the decoders of Table 2 with their fitted models and tuning | `job/runs/comparison/crowdhuman_r50_fpn_focal/seed1/` |
| the 24 risk rules: calibration losses and development scores | `job/runs/risk/` |
| timing run, clone test, dense-group test | `job/runs/timing/`, `job/runs/clone/dialdet/seed1/`, `job/runs/dense/seed1/` |
| identities and orderings checked by `tools/dial_values.py`, values for the text | `job/ledger/LEDGER.md`, `job/ledger/values.tex` |
| what goes into the minimal zip | `job/minimal.list` |
| every file of the job folder, also those not copied here | `FILES.json` |
| how the replica was made and what the script added | `SYNTHETIC_ONLY.json` |
| the job script as it ran | `job_SYNTHETIC_cpu.sh` |
| the eight checks of `check_job.py --rehearsal` on the complete folder, all exit code 0 | `validation_reports/diagnostics_*.json`, `tables_comparison.json` |
| upstream `tools/audit_run.py` on the complete folder: 1,379 passed, 362 warnings, 0 failed | `validation_reports/upstream_audit_report.json` |

Not in this copy: 480 checkpoints (1.5 GB), the evidence arrays and certificates of the per-image folders beyond the first three files (3.0 GB), six figures of the ledger, and text files above 2 MB. `FILES.json` lists them, and `run_SYNTHETIC_replica.py` writes them again.

## What this run exercised

The counts below describe the synthetic run. They are here so that the files can be read; they say nothing about the method.

- **Certificates of the deployed encoder**: 32 audit images, 25 with equal bounds and 7 uncertified. The exact optimum was requested for all 32; the offline problem was attempted for the 7 and solved for all of them. Each row carries `exact_requested`, `offline_milp_attempted`, `offline_milp_solved`, `optimum_solved` and `optimum_source`.
- **30% corruption**: every row of the deployed encoder and of the γ = 0 encoder holds `fragmentation@0.3` and `bridging@0.3`.
- **Price**: the tables hold `price_unmatched` with 130 unmatched outputs of the full model and 216 of the ρ = 0 run on the same evidence. `check_diagnostics.py --mode no_price` forms the same difference from the rows.
- **Native decoder**: `native_miss_decomposition` of the focal setting holds the counts G, H, Q and C and the three kinds of misses.
- **Risk**: 800 calibration images, 24 rules, 6 feasible; the rule is chosen by the development scores and Table F1 is written. `risk-report` did not run.
- **Dense groups**: sizes 2 to 8, each with at least two groups.
- **Tables and ledger**: 19 tables in Markdown, CSV and LaTeX; the ledger ran 170 checks; the 159 identities passed, and 11 orderings of the paper are warnings, because synthetic data have no reason to follow them.

## Marks

The script changed no file that the job wrote. It put `SYNTHETIC_ONLY.json` into `job/`, `job/tables/`, `job/ledger/`, the job's `minimal/` folder and the minimal zip.

In this copy, and only here, the 23 Markdown and LaTeX files of `job/tables/` and `job/ledger/` start with one added label line; `FILES.json` names them. Every other file is a plain copy.

225 files of the job say `is_synthetic: false` or `synthetic: false`: `union/MERGE.json`, `union/RUN_MANIFEST.json` and `registered/RUN_MANIFEST.json` of the 75 cross-fitted unions. The merge command writes that for the dataset names `coco`, `crowdhuman` and `citypersons`. `SYNTHETIC_ONLY.json` lists them.
