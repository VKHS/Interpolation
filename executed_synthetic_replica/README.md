# Executed synthetic replica of the tables job

**Project maintainer: Abdolvahab Khalili Sadaghiani (VKHS).** This collection records actual execution of `tables/dialdet_tables_arrhenius.sh` on synthetic candidates. The complete artifact branch includes trained encoder checkpoints and solver-generated certificates. Every value was computed by the code. Synthetic describes the inputs, not the fact of execution. No real dataset images, detector exports or annotations underlie these runs; their numerical outputs are not measured benchmark results of the paper. See [research project and artifact provenance](../AUTHORSHIP_AND_PROVENANCE.md).

Made by `run_SYNTHETIC_replica.py` from Dial-Det commit `3957adb` with `upstream_overlay/` applied: sixteen settings, five encoder seeds, 30 epochs, 514 commands, about two hours on a two-core CPU (Intel Xeon, 2.1 GHz). The job folder holds 54,157 files including 743 staging copies in `minimal/` (53,414 excluding those copies) and 4.78 GB. **This folder is a reading copy of approximately 21.2 MB of tracked file contents (28 MB of allocated disk space was reported originally); the complete folder is on the branch [`synthetic-replica-full`](https://github.com/VKHS/Interpolation/tree/synthetic-replica-full)**, with every checkpoint, certificate and evidence array and the text of every tensor value. Recorded paths start with `/SYNTHETIC/`, the folder of the run.

The log holds five calls of the job script: stages 1 and 2, stopped once in the fifth setting and continued (finished runs kept, the unfinished fold trained again); the other stages up to the tables; the ledger; the pack stage. The provenance file of the risk report was written between stage 2 and the other stages, with the hash of the deployed encoder.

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
| timing run, clone test, dense-group test | `job/runs/timing/`, `job/runs/clone/dialdet/seed1/`, `job/runs/dense/seed1/` |
| the 24 risk rules: calibration losses, development scores of the official toolkit, the risk report | `job/runs/risk/` |
| identities and orderings checked by `tools/dial_values.py`, values for the text | `job/ledger/LEDGER.md`, `job/ledger/values.tex` |
| what goes into the minimal zip | `job/minimal.list` |
| individual-file and grouped-folder inventory, including records not copied here | `FILES.json` |
| how the replica was made and what the script added | `SYNTHETIC_ONLY.json` |
| the job script as it ran | `job_SYNTHETIC_cpu.sh` |
| the eight checks of `check_job.py --rehearsal` on the complete folder, all exit code 0 | `validation_reports/diagnostics_*.json`, `tables_comparison.json` |
| upstream `tools/audit_run.py` on the complete folder, with its sample of certificates and with every certificate | `validation_reports/upstream_audit_report.json`, `validation_reports/upstream_audit_every_certificate.json` |
| the independent checker on every certificate file | `validation_reports/every_certificate_checked.json` |
| all 480 checkpoints: size, SHA-256, parameter count | `readable/CHECKPOINTS.json` |
| the checkpoints of the example runs: metadata, tensor inventory with a hash per tensor, tensor statistics | `readable/runs/…/training/<best, calibrated, last>/` |
| the first three evidence arrays of each example folder as JSON | `readable/runs/…/inference/evidence/` |
| the six figures of the ledger | `job/ledger/figures/` |

Not in this copy and on the branch: 480 checkpoints (1.5 GB) with the text of their tensor values, the certificates and evidence arrays of the per-image folders beyond the first three files (2.9 GB), and text files above 2 MB.

## What this run exercised

The counts below describe the synthetic run. They are here so that the files can be read; they say nothing about the method.

- **Certificates of the deployed encoder**: 32 audit images, 25 with equal bounds and 7 uncertified. The exact optimum was requested for all 32; the offline problem was attempted for the 7 and solved for all of them. Each row carries `exact_requested`, `offline_milp_attempted`, `offline_milp_solved`, `optimum_solved`, `optimum_source`, `optimum_proof` and `optimum_tolerance_grid_units`: 25 rows say `integer_bounds` with tolerance 0, 7 say `milp_tolerance` with 1,074 grid units. Table F2 prints the two shares and the share of images with an incumbent only, here none.
- **30% corruption**: every row of the deployed encoder and of the γ = 0 encoder holds `fragmentation@0.3` and `bridging@0.3`.
- **Price**: the tables hold `price_unmatched` with 128 unmatched outputs of the full model and 218 of the ρ = 0 run on the same evidence, 2.8125 per image. `check_diagnostics.py --mode no_price` forms the same difference from the rows.
- **Native decoder**: `native_miss_decomposition` of the focal setting holds the counts G, H, Q and C and the three kinds of misses.
- **Dense groups**: `DENSE_GROUPS.json` and the tables hold the sizes 2 to 8 for every method.
- **Risk report**: `runs/risk/development/` holds 24 development scores with metric `official_crowdhuman_AP50`, computed by the official CrowdHuman toolkit on `inputs/annotation_SYNTHETIC.odgt` (on the branch), and `runs/risk/report/RISK_REPORT.json` holds the report: policy records sealed and verified, development scores verified, 6 of 24 rules feasible, `risk_certificate_eligible: false` and status `bounds_only_unverified_population`, because the binding is synthetic. Table F1 takes (ρ, λ) from the risk report.
- **Mark of a synthetic run**: 1,726 JSON files of the job say `is_synthetic: true`, 524 say `synthetic: true`, none says `false`. `TABLES.md`, the LaTeX tables, `LEDGER.md`, `values.tex` and the `.dat` blocks start with the note, the figures carry it in the text field `Description` of the PNG file, and the archives are `SYNTHETIC_dialdet_tables_tables_manual_minimal.zip` and `SYNTHETIC_dialdet_tables_tables_manual_full.zip`.
- **Ledger**: 170 entries, every identity holds; 14 orderings of the paper do not hold on these synthetic numbers, which is what the audit's two ledger warnings report.

## Checks on the complete folder

- `check_job.py --rehearsal`: all eight checks exit 0. Without `--rehearsal` the checks refuse the folder with exit 2, as they must for synthetic runs.
- Upstream `tools/audit_run.py`, 25 certificates per folder: 1,380 passed, 527 warnings, 0 failed. With every certificate replayed, 19,152 of 19,152 in 356 folders: the same counts.
- `check_certificates.py`: all 38,352 certificate files of the job, the 19,200 of the risk collection included, pass the upstream independent checker (`validation_reports/every_certificate_checked.json`).
- Dial-Det's own tests on the overlaid source: 217 pass.
