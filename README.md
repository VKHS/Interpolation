# DIAL-Det research-software artifacts and validation

**Project maintainer:** [Abdolvahab Khalili Sadaghiani (VKHS)](https://github.com/VKHS).

This is a research-software artifact and validation workspace for [DIAL-Det](https://github.com/VKHS/Dial-Det). It includes genuine execution outputs—trained encoder checkpoints, optimization certificates, diagnostic records and logs—from the synthetic replica, an execution of the complete tables job on synthetic candidate inputs. Every value in them was computed by the code, and the logs hold each command. Synthetic refers to the inputs, not to whether the computational pipeline was executed.

The manuscript-derived numerical targets, the executed synthetic replica and the schema examples serve different purposes. The outputs of the synthetic replica are not measurements on COCO, CrowdHuman or CityPersons and not results of the paper, and they are not to be cited as detection performance. See [research project and artifact provenance](AUTHORSHIP_AND_PROVENANCE.md).

## Artifact versions and release status

**Use the executed reference collection, not the historical tagged fixture, for software-validation inspection.** See [artifact release notes and immutable version references](ARTIFACT_RELEASE_NOTES.md) for the proposed `executed-reference-v1.0` release, the exact source and artifact commits, archive hashes, reported verification and limitations. The existing `synthetic-benchmark-v1.0` release is a superseded analytical I/O and schema fixture, not an executed solver benchmark. The new release notes do not themselves create a tag or publish a release.

See [consistency and release status](CONSISTENCY_STATUS.md) for inventory conventions, manuscript-alignment limitations and licence scope.

## Contents

- `check_job.py`: runs every check of this workspace on one job folder and prints one summary.
- `tables_reference.json`: reported numerical targets; null denotes an unreported quantity.
- `check_tables.py`: checks actual table schema, five-seed means, direction of gains, completeness and reported values.
- `diagnostics_reference_bundle/check_diagnostics.py`: per-image schema, aggregate comparison and registered-run integrity checks.
- `diagnostics_reference_bundle/verify_run.py`: candidate/prediction/checkpoint hashes, roles, run layout, seeds and ablation configuration.
- `diagnostics_reference_bundle.zip`: the bundle folder as one file. `build_bundle_zip.py` rebuilds it, and the tests fail when it differs from the folder.
- `upstream_overlay/` and `apply_upstream_fixes.py`: corrected Dial-Det sources for the pinned commit, and the script that copies them into a separate clean checkout.
- `run_SYNTHETIC_replica.py`: runs the job script of a checkout, all thirteen stages, on synthetic candidates on a CPU.
- Branch [`synthetic-replica-full`](https://github.com/VKHS/Interpolation/tree/synthetic-replica-full): the complete job folder that this script produced from the overlay, 54,157 files including 743 staging copies in `minimal/` (53,414 excluding those copies) with all checkpoints, certificates and evidence arrays, a readable form of every binary file, and the full solver test with every certificate.
- Branch [`synthetic-replica-archive`](https://github.com/VKHS/Interpolation/tree/synthetic-replica-archive): the two archives of the pack stage, the full one in parts.
- `executed_synthetic_replica/`: reading copy of that job folder on `main`, with the log, the reports of the checks and an inventory of individual files and grouped per-image folders.
- `run_SYNTHETIC_fixture.py`: a three-second run tree of the focal diagnostics without PyTorch, for rehearsing the checks.
- `check_certificates.py`: runs the independent certificate checker of a checkout on every certificate file of a job folder, the risk collection included.
- `export_artifacts.py`: writes readable descriptions of the binary files of a job folder: metadata, tensor inventory and tensor statistics of every checkpoint, history and SHA-256 list of every training folder, JSON copies of the evidence arrays.
- `scale_test/solver_stress_SYNTHETIC.py` and `scale_test/SYNTHETIC_STRESS/`: the allocation solver of the overlaid source on synthetic evidence of the paper's size, 2,370 images with about 300 candidates each, and on a harder set at the candidate limit; one row per image and a summary.
- `scale_test/generate_SYNTHETIC.py`, `scale_test/verify_SYNTHETIC.py`: generator and verifier of a 310 MB synthetic file set for file-handling and schema tests.
- `tests/test_validation.py`: tests of all of the above.
- [Release `synthetic-benchmark-v1.0`](https://github.com/VKHS/Interpolation/releases/tag/synthetic-benchmark-v1.0), a superseded file-size test set: `DIAL_Det_SYNTHETIC_305MB_scale_test.zip`, 50,470,399 bytes, SHA-256 `d67edb90509afacb4bfec984f4df3553cd6b33445ca2ccc1fc5045b5d8c1f5eb`. It holds 26 files of artificial blocks from the first generator, for file handling and schema; no solver ran on it, and it is not the solver test of this page. Its rows do not declare the three placeholder fields, and their gate ratio differs from the solver's for images with fewer than 100 candidates, so `scale_test/verify_SYNTHETIC.py` of `main` refuses the set and says why; the verifier inside the archive reads it. The checker inside the archive is an early version without the corrections made since. The tag marks commit `4de5267`; tag and release stay as they are.

## What a correct run looks like

`tables/dialdet_tables_arrhenius.sh` in Dial-Det chains thirteen stages in one job folder. `executed_synthetic_replica/job/` shows that folder, and `executed_synthetic_replica/FILES.json` lists individual files and grouped per-image folders, with counts and sizes.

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

`upstream_overlay/` holds eight corrected files for Dial-Det commit `3957adbaa14c76ccfc11d37abcc5db88c3789d51`. They add the five results of the paper that the pinned job does not produce (last section), they record in every certificate whether the exact optimum was requested, attempted and proven and by which kind of proof, and they carry the mark of a synthetic run from the candidate manifests to the archives.

```bash
git clone https://github.com/VKHS/Dial-Det.git
git -C Dial-Det checkout 3957adbaa14c76ccfc11d37abcc5db88c3789d51
python apply_upstream_fixes.py Dial-Det            # checks the revision and the original files
python apply_upstream_fixes.py Dial-Det --apply    # copies the eight files
```

Running the overlaid job on the replica found three faults that stop the job. They are corrected in the overlay:

1. **Dense-group stage** (`dialdet/cli.py`, `dense_groups_command`). `load_decoder_models` returns the models together with their record, and the command passed both on as the models. The stage stopped with `iou_calibration needs its fitted model`. The pinned source has the same fault, so the pinned job stops at stage 10.
2. **Price comparison** (`tables/dialdet_tables_arrhenius.sh`, mechanisms stage). The full model decodes with the fallback threshold tuned on its development images; the ρ = 0 run took the fixed solver of `configs/ablations/full.json`, whose threshold is .5. The tables stage then stopped with `Price comparison changes more than rho` whenever the tuned threshold was not .5. The ρ = 0 run now takes the solver recorded by its encoder's run and changes ρ only.
3. **Offline optimum** (`dialdet/diagnostics.py`, `certificate_statistics`). The stop `MILP claimed optimum below a feasible returned objective` also fired when the offline solver ended inside its own tolerance below the returned set: 8 of 1,514 offline solves on near-tie instances, 7 to 513 grid units of 2^30, where the solver's absolute tolerance is 1,074. Inside that tolerance the returned set is now recorded as the optimum and the solver's value stays in `offline_incumbent`; beyond it the stop remains.

Two further corrections concern what the job records:

4. **Kind of proof of the optimum** (`dialdet/diagnostics.py`, `dialdet/tables.py`). An optimum is established in one of two ways, and every row now says which. `optimum_proof: "integer_bounds"`: the returned set, or the offline incumbent, attains the upper bound of the certificate. Both are integers on the grid of 2^30, so this is a proof in exact arithmetic, with `optimum_tolerance_grid_units: 0`. `optimum_proof: "milp_tolerance"`: the offline MILP ended with status optimal, which holds within the solver's tolerance of 10^-6, 1,074 grid units; the optimum is the larger of the solver's value and the returned set. An image whose exact problem was requested and not solved carries the incumbent and no proof. Table F2 prints the three cases as separate rows: optimum proven by integer bounds, optimum from the offline MILP within its tolerance, incumbent without proof of optimality. An offline incumbent above the certified upper bound stops the stage.
5. **Mark of a synthetic run** (`dialdet/crossfit.py`, `dialdet/mechanisms.py`, `dialdet/diagnostics.py`, `dialdet/tables.py`, `tools/dial_values.py`, pack stage of the job script). At the pinned commit the mark of the candidate manifests reaches the inference records and ends there: `merge-crossfit` writes `is_synthetic: false` for the dataset names `coco`, `crowdhuman` and `citypersons` whatever the manifests say, and registration, diagnostics, tables and ledger carry no mark. On the first replica 225 files said `false`. Now the union of a cross-fitted run, every registration, `DIAGNOSTICS.json`, `CLONE.json`, `DENSE_GROUPS.json`, `tables.json` and `LEDGER.json` carry `is_synthetic`; the Markdown and LaTeX tables, `LEDGER.md`, `values.tex` and the `.dat` blocks start with a note; the figures carry the note in a text field of the PNG file, with unchanged pixels; and the two archives are named `SYNTHETIC_…`. On measured candidates the fields say `false`, and the job writes no note and no prefix.

With these corrections the 217 tests of Dial-Det pass on the overlaid source, and the job runs through all thirteen stages on the replica.

Seen on the replica and left as they are:

- The retuned inference-only variants (`quadratic`, `quadratic_no_mass_loss`, `unit_mass`) still take the fallback threshold .5 of `configs/ablations/full.json`, while the trained variants use the tuned one. Only images that fall back are affected.
- `price_unmatched` stops unless the evidence arrays of the two inference runs are identical bit for bit. On one CPU they are. Two GPU nodes of different type may differ in the last bits; then run the ρ = 0 inference on the node type of the full model.
- A risk certificate with `risk_certificate_eligible: true` takes two submissions. The provenance file names the SHA-256 of the deployed encoder, and stage 2 of the same job trains that encoder. Submit `STAGES="manifests settings"`, write the provenance file with the hash of the deployed `calibrated.pt`, then submit the job again with `RISK_PROVENANCE` set; finished runs are kept. Without the file the risk stage ends after the development scores, and Table F1 takes (ρ, λ) from them.

## Replica of the whole job

The job script of the overlaid source was run on synthetic candidates: sixteen settings, five encoder seeds, 30 epochs, all thirteen stages, the same commands as on Arrhenius, the risk report included. Every candidate box, score, feature and role list is synthetic, the encoders are trained on those candidates on a CPU, and no number in it is related to a number of the paper. It shows the form of every output and proves that the stages fit together; it shows nothing about detection quality.

**The complete result is on the branch [`synthetic-replica-full`](https://github.com/VKHS/Interpolation/tree/synthetic-replica-full)**: every file of the job folder as the job wrote it (54,157 files including 743 staging copies in `minimal/` (53,414 excluding those copies), 4.78 GB), with all 480 checkpoints, all 38,352 certificates, all 5,392 evidence arrays and the 25 array files of the comparison decoders, the inputs, the logs, and a readable form of every binary file. The two archives of the pack stage are on the branch [`synthetic-replica-archive`](https://github.com/VKHS/Interpolation/tree/synthetic-replica-archive).

```bash
git clone --depth 1 --branch synthetic-replica-full https://github.com/VKHS/Interpolation.git SYNTHETIC_COLLECTION
git clone --single-branch https://github.com/VKHS/Interpolation.git      # main alone, without the two large branches
```

The branch holds 68,158 files with the readable forms and the solver test; a shallow clone of it downloads about 4 GB and unpacks to 13.6 GB. `SHA256SUMS` on the branch lists every file, and a clone works as a job folder: `python check_job.py SYNTHETIC_COLLECTION/base/outputs/dialdet_tables/tables --rehearsal --path-map /SYNTHETIC/replica=$PWD/SYNTHETIC_COLLECTION`.

`executed_synthetic_replica/` on `main` is a reading copy of the same run, approximately 21.2 MB of tracked file contents (28 MB of allocated disk space was reported originally):

- `executed_synthetic_replica/job/`: the job folder. It holds every file of the job's minimal zip, all of `tables/`, `ledger/` with its six figures and `manifests/`, and every text file of one example run of each kind, with the first three files of each per-image folder.
- `executed_synthetic_replica/readable/`: `CHECKPOINTS.json`, the list of all 480 checkpoints with size, SHA-256 and parameter count, and for the example runs the metadata, the tensor inventory with a hash per tensor and the tensor statistics of each checkpoint, and JSON copies of the first three evidence arrays of each folder. The text of every tensor value and the copies of all evidence arrays are on the branch.
- `executed_synthetic_replica/FILES.json`: an inventory of 9,000 individually listed files and 778 grouped per-image folders; excludes staging copies in `minimal/`.
- `executed_synthetic_replica/logs/`: the `.out` and `.err` files of the job.
- `executed_synthetic_replica/validation_reports/`: the eight reports of `check_job.py --rehearsal` on the complete folder, all with exit code 0, and two reports of upstream `tools/audit_run.py` on it. With the audit's own sample of 25 certificates per folder: 1,380 passed, 527 warnings, 0 failed. With every certificate replayed, 19,152 of 19,152 in 356 folders: again 1,380 passed, 527 warnings, 0 failed. `check_certificates.py` on all 38,352 certificate files of the job, the 19,200 of the risk collection included: every one passes the upstream independent checker. The warnings of the audit are the audit's notice of a synthetic run on 525 stage records and the 14 orderings of the ledger that synthetic data do not follow.
- `executed_synthetic_replica/SYNTHETIC_ONLY.json`: how the replica was made.

What the run shows beyond the form of the files:

- **Risk report.** The 24 development scores come from the official CrowdHuman toolkit (`CROWDHUMAN_EVALUATOR`, metric `official_crowdhuman_AP50`) on an annotation file in ODGT form that holds the synthetic boxes, and `risk-report` ran with a provenance file. The policy records are sealed and verified, the development scores are verified, 6 of 24 rules are feasible. The binding is synthetic, so the report says `risk_certificate_eligible: false` and `bounds_only_unverified_population`, and Table F1 takes its rule from the risk report.
- **Mark of a synthetic run.** No file of the job says `is_synthetic: false` or `synthetic: false`; 1,726 JSON files say `is_synthetic: true`, 524 say `synthetic: true`, and the archives are named `SYNTHETIC_…`.
- **Kind of proof.** Of the 32 focal audit images, 25 have an optimum proven by integer bounds and 7 an optimum from the offline MILP within its tolerance; none is left with an incumbent only. Table F2 prints the three rows.

To produce the complete folder again:

```bash
python -m pip install numpy scipy matplotlib torch
git clone https://github.com/megvii-model/CrowdDetection.git      # the official CrowdHuman toolkit, for the development scores
python run_SYNTHETIC_replica.py --dialdet Dial-Det --work SYNTHETIC_REPLICA_RUN --crowdhuman-evaluator CrowdDetection
python check_job.py SYNTHETIC_REPLICA_RUN/base/outputs/dialdet_tables/tables --rehearsal
python export_artifacts.py SYNTHETIC_REPLICA_RUN/base/outputs/dialdet_tables/tables --output SYNTHETIC_READABLE --evidence 1000000
```

`--dialdet` is a checkout at the pinned commit, clean or with the overlay applied. On the clean checkout the dense-group command stops with the first fault above, so the job ends at stage 10. The run executed 514 commands in about two hours on a two-core CPU. While it runs, `tail -f SYNTHETIC_REPLICA_RUN/base/logs/dialdet_tables_manual.out` shows the stages; `--resume` continues a stopped run. Without `--crowdhuman-evaluator` the development scores use the command's own matching proxy and `risk-report` does not run, as in a job without `RISK_PROVENANCE`.

With `--crowdhuman-evaluator` the script changes one thing in its copy of the job script, `job_SYNTHETIC_cpu.sh`, and nothing in the checkout: `--device cuda` becomes `--device cpu`. Without it, the script also replaces the evaluator arguments of the development scores by `--allow-matching-proxy`. `module` is a shell function that does nothing. It runs stages 1 and 2 first, writes the provenance file with the hash of the deployed encoder, and then runs the other stages, as a job on measured candidates does in two submissions. The script changes no file that the job writes; the marks in the tables, the ledger and the archive names come from the overlaid code. It puts `SYNTHETIC_ONLY.json` into the job folder, into `minimal/` and into the minimal zip.

`export_artifacts.py` works on any job folder, also on one of measured candidates. It reads every checkpoint with PyTorch's restricted loader and writes for each one, in the output folder under the path of the checkpoint, `checkpoint_metadata.json` (architecture, training configuration, seed, epoch, temperature, sizes), `tensor_inventory.json` (name, shape, type and SHA-256 of every tensor), `tensor_statistics.csv` (minimum, maximum, mean, standard deviation, norm, zeros, values that are not finite) and `tensor_values.json` (every value as text that reads back to the stored value, checked while writing); per training folder `training_history.json` and `SHA256SUMS`; with `--evidence N` a JSON copy of the first N evidence arrays of every folder, here all of them; and a JSON copy of every other array file. `--no-values` leaves out the text of the tensor values, which takes about three times the space of the checkpoints. The binary files stay as they are.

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

The audit replays 25 certificates per folder; `--certificates 1000000` makes it replay all of them. `python check_certificates.py /path/to/outputs/dialdet_tables/tables --dialdet Dial-Det --jobs 8` runs the upstream independent checker on every certificate file, also on those of the risk collection, which the audit does not replay.

For a copy of the job folder in another place, add `--path-map /original/root=/new/root`. The candidate manifest records every candidate file by its absolute path in the folder of the detector job, so a copy needs a second `--path-map` for that folder. The copy must hold the candidate files, the predictions and the training folders; the job's `_minimal.zip` does not.

In budgets mode pass the five distinct seed files. In timing and removal modes pass one file from the appropriate registered run. In `no_price` mode pass the file of the ρ = 0 run and, with `--paired`, the file of the full model of the same seed. Exit 2 means invalid/incomplete inputs, a file that is missing or cannot be read, or provenance failure; exit 1 means missing/different numerical targets; exit 0 means the tested comparisons agreed. `--schema-only` skips provenance and is never evidence. Run layout is checked, but paths and hashes alone cannot prove authenticity; use the upstream audit and certificate replay. Timing and other modes are not interchangeable. This checker deliberately fails closed if sidecars or the original data are missing.

Printed values are compared at their printed precision. Differences of rounded Table 2 entries are compared within 0.015. Notes that exist only in the reference (`estimate_source`, `selection_source`) are not compared. Counts that the paper prints in thousands (oracle and corruption misses, the misses of the native decoder) are formed from the tables' own counts. Certificates are accepted in the form of the pinned commit and in the form of the overlay; in the overlay's form the request, attempt and solved flags must agree with the bounds and with the result fields.

## The solver at the paper's size

The replica has about 18 candidates per image. `scale_test/solver_stress_SYNTHETIC.py` runs the allocation solver of a checkout, the code that the job runs, on synthetic evidence of the size the paper reports: `paper` has 2,370 images, the size of the focal audit set. The number of candidates is drawn around 312 and cut at the limit of 500, which gives a mean of 299; there are many small components and a few large ones, and about two linked pairs per candidate. `hard` has 120 images at the candidate limit of 500, with larger components, people whose candidates are weakly linked, strong false links between people, a component above the split limit of 256 in about every tenth image, and a quality value that is not finite in about one image of twenty. The evidence is drawn at random with fixed seeds; nothing in it is fitted to the paper, and the outcome says nothing about the method.

| | `paper` | `hard` |
|---|---|---|
| images | 2,370 | 120 |
| candidates per image: mean, 99th percentile, maximum | 299, 500, 500 | 500, 500, 500 |
| linked pairs per candidate: mean, maximum | 1.95, 4.95 | 3.44, 5.02 |
| components per image, mean | 112 | 82 |
| largest component: median, 99th percentile | 27, 196 | 30, 256 |
| components solved by enumeration | 96.3% | 85.7% |
| LPs per image: median, 99th percentile | 87, 233 | 297, 375 |
| images with a split component | 23 (1.0%) | 16 (13.3%) |
| status: rounded optimum | 973 (41.1%) | 27 (22.5%) |
| status: certified within the gate | 1,184 (50.0%) | 76 (63.3%) |
| status: uncertified | 213 (9.0%) | 13 (10.8%) |
| status: fallback to the local rule | 0 (0.0%) | 4 (3.3%) |
| offline optimum: attempted, solved, returned set optimal | 120, 116, 112 | 40, 40, 31 |
| optimum proven by integer bounds | 973 | 27 |
| optimum from the offline MILP within its tolerance | 116 | 40 |
| exact problem requested and not solved | 4 | 0 |
| stops of a safeguard | 0 | 0 |
| processor time of the solver per image in seconds: mean, median, 99th percentile, maximum | 2.42, 1.44, 22.5, 35.2 | 10.03, 5.38, 38.7, 40.3 |
| certificate files, evidence files | 2,370, 2,370 | 116, 120 |

Candidates, components and linked pairs follow the workload that Table F3 of the paper reports. The number of LPs does not: Table F3 gives a median of 6 LPs per image and 64 at the 99th percentile, and both sets need many more, so their times are not the times of the paper's workload. LPs are counted as the job counts them, from the stored certificates; `--verify` prints the count.

Every stored certificate was checked again with the upstream independent checker, and 36 images were solved again from their stored evidence with the same result. The offline optimum was computed for the first 60 images with differing bounds of each half of `paper` and for the first 40 of `hard`. Four offline problems of `paper`, three of them on images with a split component, ended at the limit of 30 seconds of elapsed time on a shared processor, about 10 seconds of processor time; these rows carry the incumbent and no proof. The four fallbacks of `hard` are the images with a value that is not finite: the solver answers them with its local rule and the reason `Quality and affinity must be finite.` Times are processor time of one thread on the CPU of the replica, an Intel Xeon at 2.1 GHz. In the timing protocol of the paper the allocation and checking stages run on one CPU core as well, so these times are of the same kind as the stage times of Table F3; `check_diagnostics.py --mode timing` compares the times of a measured run with that table.

- `scale_test/SYNTHETIC_STRESS/paper/` and `hard/`: `stress_rows.jsonl`, one row per image (candidates, linked pairs, status, bounds, components, split, time, kind of proof, hashes of its two files), and `STRESS_SUMMARY.json`.
- Branch `synthetic-replica-full`, `stress/paper/` and `stress/hard/`: the same, and for every image `certificates/<image>.json`, the complete certificate of the solver (about 1 MB each), and `evidence/<image>.npz` with `q`, `r`, `mass`, `candidate_ids` and `budget` as the solver received them.

```bash
python scale_test/solver_stress_SYNTHETIC.py --dialdet Dial-Det --output SYNTHETIC_STRESS_RUN/half1 --images 1185 --seed 1 --offline 60
python scale_test/solver_stress_SYNTHETIC.py --dialdet Dial-Det --output SYNTHETIC_STRESS_RUN/half2 --images 1185 --seed 2 --offline 60
python scale_test/solver_stress_SYNTHETIC.py --merge SYNTHETIC_STRESS_RUN/half1 SYNTHETIC_STRESS_RUN/half2 --output SYNTHETIC_STRESS_RUN/paper
python scale_test/solver_stress_SYNTHETIC.py --dialdet Dial-Det --profile hard --output SYNTHETIC_STRESS_RUN/hard --images 120 --offline 40
python scale_test/solver_stress_SYNTHETIC.py --dialdet Dial-Det --output SYNTHETIC_STRESS_RUN/paper --verify --replay 24
```

`--dialdet` is a checkout with the overlay applied; the kind of proof is recorded by the overlay. The solver took 96 minutes of processor time for `paper` and 20 minutes for `hard`.

## File-size test

```bash
python scale_test/generate_SYNTHETIC.py --out SYNTHETIC_SCALE --target-mb 300
python scale_test/verify_SYNTHETIC.py SYNTHETIC_SCALE
```

This writes 26 files of 2,370 rows, about 310 MB, for testing file handling at realistic size. Each row is an artificial image of symmetric blocks of 1–12 identical candidates and carries synthetic marks; the checker rejects every row. Certificate bounds, status and gate ratio were checked against the pinned Dial-Det solver on a sample of rows. The fields named in `placeholder_fields` hold fixed stand-in values, timing is null, and oracle and corruption outputs are absent. For what each field of a real row contains, use the replica or the fixture, where the real code computes all of them. The archive of the release `synthetic-benchmark-v1.0` came from the first generator: it does not declare the placeholder fields, and its gate ratio differs from the solver's for images with fewer than 100 candidates. `verify_SYNTHETIC.py` stops on it with that message.

## Tests

```bash
python -m unittest discover -s tests
DIALDET_CHECKOUT=./Dial-Det python -m unittest discover -s tests
```

The second form takes a checkout at the pinned commit. It also applies the overlay to a clone of it, tests the five corrections, runs the solver through the stress tool, builds the replica's synthetic inputs, and rehearses all eight checks on the fixture from the pinned and from the overlaid source. The tests of the checkpoint export need PyTorch and are skipped without it.

## What the pinned commit does not produce

At commit `3957adb` the job does not produce five results that the paper prints, and it stops at stage 10. The overlay adds all five. On a job of the pinned source each of them is reported as below.

1. **30% corruption** (Sec. 3, Fig. 4a: +.66k, +.48k and +.83k misses). `CORRUPTION` in the job script and `corruption_shares` in `configs/tables.json` stop at `0.2`. The overlay adds `0.3` to both. Without it: exit code 2 in the `full` and `no_transitivity` modes, "30% corruption is missing".
2. **Groups of eight people** (Sec. 3, Fig. 4b: 89, 83 and 71%). The dense stage and `dense_groups.sizes` in `configs/tables.json` stop at 6. The overlay extends both to 8. Without it: exit code 1, `dense_groups.8` unavailable.
3. **Exact optimum obtained offline, 99.6% of audit images** (Table F2). `certificate_table` writes `exact_optimum`, the share of returned sets that are optimal among the images with an exact result. The printed value is the share of audit images whose exact problem was solved. The overlay writes it as `offline_exact_solved_share`. Without it: exit code 1 in `check_tables.py`; `check_diagnostics.py` forms the share from the rows.
4. **6.0k misses of the native decoder** (Sec. 1). `setting_result` writes the pooled rate `r_N` and no count. The overlay writes `native_miss_decomposition` with the counts. Without it: exit code 1, `native_total_misses_thousands` unavailable.
5. **.31 unmatched outputs per image removed by the price** (Sec. 3). The diagnostics stage does not cover the ρ = 0 run. The overlay adds its diagnostics and writes `price_unmatched` to the tables; `check_diagnostics.py --mode no_price` forms the same difference from the rows. Without it: exit code 1, "the job wrote no diagnostics of the rho = 0 run".

These results require genuine runs of the corrected source. This workspace does not modify the Dial-Det repository, retag historical releases, or substitute generated values for unobserved metrics.

Source: [VKHS/Dial-Det](https://github.com/VKHS/Dial-Det).
