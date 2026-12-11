# DIAL-Det comparison and validation workspace

This is a **validation workspace, not a measured experimental release**. The paper-derived JSON contains printed aggregate values; the synthetic tools and the synthetic replica are software tests only, and nothing in them is fitted to the paper's numbers. Do not cite any of it as evidence of detection performance or upload it to the research artifact release as measurements.

## Contents

- `check_job.py`: runs every check of this workspace on one job folder and prints one summary.
- `tables_reference.json`: reported numerical targets; null denotes an unreported quantity.
- `check_tables.py`: checks actual table schema, five-seed means, direction of gains, completeness and reported values.
- `diagnostics_reference_bundle/check_diagnostics.py`: per-image schema, aggregate comparison and registered-run integrity checks.
- `diagnostics_reference_bundle/verify_run.py`: candidate/prediction/checkpoint hashes, roles, run layout, seeds and ablation configuration.
- `diagnostics_reference_bundle.zip`: the bundle folder as one file. `build_bundle_zip.py` rebuilds it, and the tests fail when it differs from the folder.
- `upstream_overlay/` and `apply_upstream_fixes.py`: corrected Dial-Det sources for the pinned commit, and the script that copies them into a separate clean checkout.
- `run_SYNTHETIC_replica.py`: runs the job script of a checkout, all thirteen stages, on synthetic candidates on a CPU.
- `SYNTHETIC_REPLICA/`: reading copy of the job folder that this script produced from the overlay, with the log, the reports of the checks and a list of every file the job wrote.
- `run_SYNTHETIC_fixture.py`: a three-second run tree of the focal diagnostics without PyTorch, for rehearsing the checks.
- `scale_test/`: generator and verifier of a 310 MB synthetic file set for file-handling and schema tests.
- `tests/test_validation.py`: tests of all of the above.
- [Historical full-size synthetic stress test](https://github.com/VKHS/Interpolation/releases/tag/synthetic-benchmark-v1.0): 50,470,399 bytes compressed; made by the first generator and contains the old reference checker. Use current main for validation. The historical tag and release are intentionally preserved.

## What a correct run looks like

`tables/dialdet_tables_arrhenius.sh` in Dial-Det chains thirteen stages in one job folder. `SYNTHETIC_REPLICA/job/` shows that folder, and `SYNTHETIC_REPLICA/FILES.json` lists every file of it with its size.

| Stage | Written below the job folder | Used for |
|---|---|---|
| 1 manifests | `manifests/<export>/manifest.json`, or `fold_0.json` and `fold_1.json` | every later stage |
| 2 settings | `runs/<export>/seed1..5/run/` with `training/`, `tuning/`, `inference/`, `evaluation/`; cross-fitted exports have `fold_0/`, `fold_1/` and `union/`; `registered/RUN.json` | Table 1, Table F6, heterogeneity |
| 3 native | `runs/<export>/native/NATIVE_REPORT.json` | `r_N` and the misses of the native decoder |
| 4 mechanisms | `runs/mechanisms/<variant>/seed1..5/`: trained variants as in stage 2, the others with `solver.json` or `tuning/`, `inference/`, `registered/` | mechanism cells and family, the price |
| 5 comparison | `runs/comparison/<export>/seed1..5/` with `decoder_models/`, `tuning/`, `inference/`, `registered/` | Table 2, dense-group test |
| 6 risk | `runs/risk/collection/`, `runs/risk/development/`, and `runs/risk/report/` with `RISK_PROVENANCE` | Table F1 |
| 7 timing | `runs/timing/<focal export>/inference/`, `registered/` | latency of Table F3 |
| 8 diagnostics | `diagnostics/diagnostics.jsonl` and `DIAGNOSTICS.json` beside the five focal seeds, the removals, the timing run and, with the overlay, the ρ = 0 run | Tables F2 to F5, oracle sequence, corruption test, the price |
| 9 clone | `runs/clone/<variant>/seed1..5/CLONE.json` | clone test |
| 10 dense | `runs/dense/seed1..5/DENSE_GROUPS.json` | dense-group test |
| 11 tables | `tables/tables.json`, `TABLES.json`, `TABLES.md`, `csv/`, `latex/` | every table |
| 12 ledger | `ledger/LEDGER.md`, `LEDGER.json`, `values.json`, `values.tex`, `data/`, `figures/` | values in the text, data blocks, figures |
| 13 pack | `minimal.list`, `minimal/`, and `<tag>_minimal.zip` and `<tag>_full.zip` in the outputs folder | the two archives |

The run is judged in two layers.

1. **Rows and run files.** This layer depends on no printed number and has to pass completely: the upstream tests, upstream `tools/audit_run.py` without failures, the identities of upstream `tools/dial_values.py`, and no exit code 2 from `check_job.py`. This is what a correct implementation must reach.
2. **Printed values.** Exit code 1 lists every printed value that differs from the measured one or cannot be computed. A difference is not an implementation error: the measured value is the result.

## The overlay

`upstream_overlay/` holds five corrected files for Dial-Det commit `3957adbaa14c76ccfc11d37abcc5db88c3789d51`. They add the five results of the paper that the pinned job does not produce (last section), and they record in every certificate whether the exact optimum was requested, attempted and proven.

```bash
git clone https://github.com/VKHS/Dial-Det.git
git -C Dial-Det checkout 3957adbaa14c76ccfc11d37abcc5db88c3789d51
python apply_upstream_fixes.py Dial-Det            # checks the revision and the original files
python apply_upstream_fixes.py Dial-Det --apply    # copies the five files
```

Running the overlaid job on the replica found three faults that stop the job. They are corrected in the overlay:

1. **Dense-group stage** (`dialdet/cli.py`, `dense_groups_command`). `load_decoder_models` returns the models together with their record, and the command passed both on as the models. The stage stopped with `iou_calibration needs its fitted model`. The pinned source has the same fault, so the pinned job stops at stage 10.
2. **Price comparison** (`tables/dialdet_tables_arrhenius.sh`, mechanisms stage). The full model decodes with the fallback threshold tuned on its development images; the ρ = 0 run took the fixed solver of `configs/ablations/full.json`, whose threshold is .5. The tables stage then stopped with `Price comparison changes more than rho` whenever the tuned threshold was not .5. The ρ = 0 run now takes the solver recorded by its encoder's run and changes ρ only.
3. **Offline optimum** (`dialdet/diagnostics.py`, `certificate_statistics`). The stop `MILP claimed optimum below a feasible returned objective` also fired when the offline solver ended inside its own tolerance below the returned set: 8 of 1,514 offline solves on near-tie instances, 7 to 513 grid units of 2^30, where the solver's absolute tolerance is 1,074. Inside that tolerance the returned set is now recorded as the optimum and the solver's value stays in `offline_incumbent`; beyond it the stop remains.

With these corrections the 217 tests of Dial-Det pass on the overlaid source, and the job runs through all thirteen stages on the replica.

Seen on the replica and left as they are:

- The retuned inference-only variants (`quadratic`, `quadratic_no_mass_loss`, `unit_mass`) still take the fallback threshold .5 of `configs/ablations/full.json`, while the trained variants use the tuned one. Only images that fall back are affected.
- `price_unmatched` stops unless the evidence arrays of the two inference runs are identical bit for bit. On one CPU they are. Two GPU nodes of different type may differ in the last bits; then run the ρ = 0 inference on the node type of the full model.
- A synthetic run is marked in its manifests and inference records only. `merge-crossfit` writes `is_synthetic: false` for the dataset names `coco`, `crowdhuman` and `citypersons` whatever the manifests say, so each cross-fitted union and its registration are recorded as not synthetic; the diagnostics rows, the tables and the ledger carry no mark at all. The replica script puts a marker file beside them and lists the files that say `false`.

## Replica of the whole job

`SYNTHETIC_REPLICA/` is what the job script of the overlaid source wrote on synthetic candidates: sixteen settings, five encoder seeds, all thirteen stages, the same commands as on Arrhenius. Every candidate box, score, feature and role list is synthetic, the encoders are trained on those candidates for a few epochs on a CPU, and no number in it is related to a number of the paper. It shows the form of every output and proves that the stages fit together; it shows nothing about detection quality.

- `SYNTHETIC_REPLICA/job/`: the job folder. It holds every file of the job's minimal zip, all of `tables/`, `ledger/` and `manifests/`, and every text file of one example run of each kind, with the first three files of each per-image folder. Checkpoints, evidence arrays, figures and files above 2 MB are left out.
- `SYNTHETIC_REPLICA/FILES.json`: every file the job wrote, with its size and whether it is in the minimal zip and in this copy. A JSON file that is not in the copy is outlined once.
- `SYNTHETIC_REPLICA/logs/`: the `.out` and `.err` files of the job.
- `SYNTHETIC_REPLICA/validation_reports/`: the eight reports of `check_job.py --rehearsal` on the complete folder, all with exit code 0, and the report of upstream `tools/audit_run.py` on it: 1,379 passed, 362 warnings, 0 failed. The warnings are the audit's notice of a synthetic run on 359 stage records, the marker file in `tables/`, and the 11 orderings of the ledger.
- `SYNTHETIC_REPLICA/SYNTHETIC_ONLY.json`: how the replica was made.

To produce the complete folder, with checkpoints and both zips:

```bash
python -m pip install numpy scipy matplotlib torch
python run_SYNTHETIC_replica.py --dialdet Dial-Det --work SYNTHETIC_REPLICA_RUN
python check_job.py SYNTHETIC_REPLICA_RUN/base/outputs/dialdet_tables/tables --rehearsal
```

`--dialdet` is a checkout at the pinned commit, clean or with the overlay applied. On the clean checkout the dense-group command stops with the first fault above, so the job ends at stage 10. The run took 73 minutes on two CPU cores and wrote 53,269 files of 4.8 GB, and the two zips of 1.7 GB and 2.2 MB. While it runs, `tail -f SYNTHETIC_REPLICA_RUN/base/logs/dialdet_tables_manual.out` shows the stages; `--resume` continues a stopped run.

The script changes two things in its copy of the job script, `job_SYNTHETIC_cpu.sh`, and nothing in the checkout: `--device cuda` becomes `--device cpu`, and the development scores of the 24 risk rules use the command's own matching proxy (`--allow-matching-proxy`) because synthetic images have no CrowdHuman annotation file. `module` is a shell function that does nothing. `risk-report` does not run, as in a job without `RISK_PROVENANCE`. The script changes no file that the job writes. It puts `SYNTHETIC_ONLY.json` into the job folder, into `tables/`, `ledger/` and `minimal/` and into the minimal zip; `check_tables.py` reads that file beside `tables.json`. In the reading copy of this repository the Markdown and LaTeX files of `tables/` and `ledger/` start with one added label line.

## Rehearse the checks without PyTorch

The fixture writes the run tree of the focal diagnostics in three seconds. It uses the upstream test helper for evidence and the real allocation, diagnostics and table code. It does not use a trained model; `training_summary.json` and `calibrated.pt` are labelled stand-ins, all timing fields are null, and its numbers say nothing about the paper's. It accepts a checkout at the pinned commit, clean or with the overlay applied.

```bash
python -m pip install numpy scipy
python run_SYNTHETIC_fixture.py --dialdet Dial-Det --output SYNTHETIC_EXECUTED --images 12
python check_job.py SYNTHETIC_EXECUTED --rehearsal
```

`check_job.py` runs eight checks and prints one line for each: the seven diagnostics modes (`full`, `budgets`, `timing`, `no_rescue`, `no_transitivity`, `no_mass_loss`, `no_price`) and the tables. Under a failed check it prints what failed. Its exit code is the highest of the eight, and the reports go to `validation_reports/`.

On a synthetic tree every check ends with exit code 0 when rows, run files and hashes are consistent. `--rehearsal` accepts only runs marked synthetic, takes the population from the manifest and compares nothing with the printed values; it is never evidence. On a folder that holds `exports.list`, as the replica does, the tables must hold all sixteen settings and every section. Without `--rehearsal` the same files are rejected with exit code 2. A wrong file for a mode, the same seed given twice, a changed prediction or candidate file, and a wrong training seed are each reported by name.

Each check can also be run alone:

```bash
R=SYNTHETIC_EXECUTED/runs
C="python diagnostics_reference_bundle/check_diagnostics.py"
$C $R/crowdhuman_r50_fpn_focal/seed1/diagnostics/diagnostics.jsonl --mode full --rehearsal
$C $R/crowdhuman_r50_fpn_focal/seed{1,2,3,4,5}/diagnostics/diagnostics.jsonl --mode budgets --rehearsal
$C $R/timing/crowdhuman_r50_fpn_focal/diagnostics/diagnostics.jsonl --mode timing --rehearsal
for v in no_rescue no_transitivity no_mass_loss; do $C $R/mechanisms/$v/seed1/diagnostics/diagnostics.jsonl --mode $v --rehearsal; done
$C $R/mechanisms/no_price/seed1/diagnostics/diagnostics.jsonl --mode no_price --paired $R/crowdhuman_r50_fpn_focal/seed1/diagnostics/diagnostics.jsonl --rehearsal
python check_tables.py SYNTHETIC_EXECUTED/tables/tables.json --rehearsal
```

## Validate genuine results

Run the check where the job ran, so that every recorded path still exists. The job folder is the one that holds `runs/` and `tables/tables.json`:

```bash
python check_job.py /path/to/outputs/dialdet_tables/tables
```

Run upstream `tools/audit_run.py --root` on the same folder first. The checks need Python 3.9 or later and no other package.

For a copy of the job folder in another place, add `--path-map /original/root=/new/root`. The candidate manifest records every candidate file by its absolute path in the folder of the detector job, so a copy needs a second `--path-map` for that folder. The copy must hold the candidate files, the predictions and the training folders; the job's `_minimal.zip` does not.

In budgets mode pass the five distinct seed files. In timing and removal modes pass one file from the appropriate registered run. In `no_price` mode pass the file of the ρ = 0 run and, with `--paired`, the file of the full model of the same seed. Exit 2 means invalid/incomplete inputs, a file that is missing or cannot be read, or provenance failure; exit 1 means missing/different numerical targets; exit 0 means the tested comparisons agreed. `--schema-only` skips provenance and is never evidence. Run layout is checked, but paths and hashes alone cannot prove authenticity; use the upstream audit and certificate replay. Timing and other modes are not interchangeable. This checker deliberately fails closed if sidecars or the original data are missing.

Printed values are compared at their printed precision. Differences of rounded Table 2 entries are compared within 0.015. Notes that exist only in the reference (`estimate_source`, `selection_source`) are not compared. Counts that the paper prints in thousands (oracle and corruption misses, the misses of the native decoder) are formed from the tables' own counts. Certificates are accepted in the form of the pinned commit and in the form of the overlay; in the overlay's form the request, attempt and solved flags must agree with the bounds and with the result fields.

## Scale test

```bash
python scale_test/generate_SYNTHETIC.py --out SYNTHETIC_SCALE --target-mb 300
python scale_test/verify_SYNTHETIC.py SYNTHETIC_SCALE
```

This writes 26 files of 2,370 rows, about 310 MB, for testing file handling at realistic size. Each row is an artificial image of symmetric blocks of 1–12 identical candidates and carries synthetic marks; the checker rejects every row. Certificate bounds, status and gate ratio were checked against the pinned Dial-Det solver on a sample of rows. The fields named in `placeholder_fields` hold fixed stand-in values, timing is null, and oracle and corruption outputs are absent. For what each field of a real row contains, use the replica or the fixture, where the real code computes all of them. The archive of the historical release came from the first generator: its gate ratio differs from the solver's for images with fewer than 100 candidates.

## Tests

```bash
python -m unittest discover -s tests
DIALDET_CHECKOUT=./Dial-Det python -m unittest discover -s tests
```

The second form takes a checkout at the pinned commit. It also applies the overlay to a clone of it, tests the three corrections, builds the replica's synthetic inputs, and rehearses all eight checks on the fixture from the pinned and from the overlaid source.

## What the pinned commit does not produce

At commit `3957adb` the job does not produce five results that the paper prints, and it stops at stage 10. The overlay adds all five. On a job of the pinned source each of them is reported as below.

1. **30% corruption** (Sec. 3, Fig. 4a: +.66k, +.48k and +.83k misses). `CORRUPTION` in the job script and `corruption_shares` in `configs/tables.json` stop at `0.2`. The overlay adds `0.3` to both. Without it: exit code 2 in the `full` and `no_transitivity` modes, "30% corruption is missing".
2. **Groups of eight people** (Sec. 3, Fig. 4b: 89, 83 and 71%). The dense stage and `dense_groups.sizes` in `configs/tables.json` stop at 6. The overlay extends both to 8. Without it: exit code 1, `dense_groups.8` unavailable.
3. **Exact optimum obtained offline, 99.6% of audit images** (Table F2). `certificate_table` writes `exact_optimum`, the share of returned sets that are optimal among the images with an exact result. The printed value is the share of audit images whose exact problem was solved. The overlay writes it as `offline_exact_solved_share`. Without it: exit code 1 in `check_tables.py`; `check_diagnostics.py` forms the share from the rows.
4. **6.0k misses of the native decoder** (Sec. 1). `setting_result` writes the pooled rate `r_N` and no count. The overlay writes `native_miss_decomposition` with the counts. Without it: exit code 1, `native_total_misses_thousands` unavailable.
5. **.31 unmatched outputs per image removed by the price** (Sec. 3). The diagnostics stage does not cover the ρ = 0 run. The overlay adds its diagnostics and writes `price_unmatched` to the tables; `check_diagnostics.py --mode no_price` forms the same difference from the rows. Without it: exit code 1, "the job wrote no diagnostics of the rho = 0 run".

These results require genuine runs of the corrected source. This workspace does not modify the Dial-Det repository, retag historical releases, or substitute generated values for unobserved metrics.

Source: [VKHS/Dial-Det](https://github.com/VKHS/Dial-Det).
