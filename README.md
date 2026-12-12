# SYNTHETIC replica of the DIAL-Det tables job: the complete collection

**Everything on this branch is synthetic.** It is the complete output of `tables/dialdet_tables_arrhenius.sh` of Dial-Det commit `3957adb` with the overlay of the `main` branch applied, on synthetic candidates, made by `run_SYNTHETIC_replica.py` of `main`. No image, detector or dataset annotation stands behind it, no number is a result of the paper, and nothing is fitted to the paper. The `main` branch explains the tools and holds a reading copy of 28 MB in `executed_synthetic_replica/`.

```bash
git clone --depth 1 --branch synthetic-replica-full https://github.com/VKHS/Interpolation.git SYNTHETIC_COLLECTION
cd SYNTHETIC_COLLECTION
sha256sum --quiet -c SHA256SUMS
```

## What is here

| Path | Content |
|---|---|
| `base/outputs/dialdet_tables/tables/` | the job folder, every file as the job wrote it: 54,157 files, 4.78 GB. `manifests/`, `runs/` (sixteen settings with five seeds, mechanisms, comparison, risk, timing, clone, dense), `tables/`, `ledger/`, `minimal/` |
| `base/outputs/SYNTHETIC_dialdet_tables_tables_manual_minimal.zip` | the minimal archive of the pack stage. Both archives are on the branch `synthetic-replica-archive` |
| `base/logs/` | the `.out` and `.err` files of the job |
| `inputs/` | the synthetic candidates of the fifteen exports, the role lists, the annotation file in ODGT form and the provenance file of the risk report |
| `readable/` | a readable form of every binary file of the job folder (next section) |
| `stress/` | the allocation solver at the paper's size: `paper/` with 2,370 images, `hard/` with 120 images, each image with its complete certificate and its evidence arrays |
| `validation_reports/` | the eight reports of `check_job.py --rehearsal`, the two reports of upstream `tools/audit_run.py`, and the report of `check_certificates.py` |
| `job_SYNTHETIC_cpu.sh`, `SYNTHETIC_ONLY.json` | the job script as it ran, and how the replica was made |
| `SHA256SUMS` | SHA-256 of every other file of the branch |

In the job folder: 480 checkpoints (`best.pt`, `calibrated.pt` and `last.pt` of 160 training folders, 1.53 GB), 38,352 certificates (2.9 GB), 5,392 evidence arrays and 25 array files of the comparison decoders (`.npz`), 306 files of per-image rows and predictions (`.jsonl`), 19 tables in three formats, the ledger with its six figures.

## Binary files and their readable form

Every binary file is on the branch as the job wrote it. `readable/` mirrors the job folder and holds, for the same paths:

| File | Content |
|---|---|
| `…/training/<best, calibrated, last>/checkpoint_metadata.json` | size and SHA-256 of the checkpoint, architecture, training configuration, seed, epoch, temperature, image lists as length and hash |
| `…/training/<…>/tensor_inventory.json` | name, shape, type, element count and SHA-256 of every tensor |
| `…/training/<…>/tensor_statistics.csv` | minimum, maximum, mean, standard deviation, norm, zeros and values that are not finite, per tensor |
| `…/training/<…>/tensor_values.json` | every value of every tensor as text. Each value is the shortest decimal text that reads back to the stored value; this was checked for every tensor while the file was written |
| `…/training/training_history.json` | loss and development measurements per epoch |
| `…/training/SHA256SUMS` | SHA-256 of every file of the training folder |
| `…/inference/evidence/<image>.json` | the arrays of the evidence file: `q`, `r`, `d`, `candidate_ids`, `quality_probs`, `support`, `overlap`, `rescue` |
| `…/decoder_models/<name>.json` | the arrays of a fitted comparison decoder |
| `readable/CHECKPOINTS.json` | all 480 checkpoints with size, SHA-256 and parameter count |

`best.pt` and `calibrated.pt` of a training folder hold the same 49 model tensors, as their hashes in the inventories show; `calibrated.pt` adds the fitted temperature. `last.pt` holds the weights of the last epoch, the optimizer state and the state of the random generator. A checkpoint loads with `torch.load(path, weights_only=True)`. The readable files were written by `export_artifacts.py` of `main`.

## Checks on this collection

- `check_job.py --rehearsal`: all eight checks exit 0. Without `--rehearsal` the checks refuse the folder with exit 2, as they must for synthetic runs.
- Upstream `tools/audit_run.py` with its sample of 25 certificates per folder: 1,380 passed, 527 warnings, 0 failed. With every certificate replayed, 19,152 of 19,152 in 356 folders: the same counts. The warnings are the audit's notice of a synthetic run on 525 stage records and the 14 orderings of the ledger that synthetic data do not follow.
- `check_certificates.py`: all 38,352 certificate files, the 19,200 of the risk collection included, pass the upstream independent checker.
- The risk report ran inside the job: 24 development scores from the official CrowdHuman toolkit, policy records sealed and verified, 6 of 24 rules feasible, `risk_certificate_eligible: false` because the binding is synthetic.
- No JSON file of the job says `is_synthetic: false` or `synthetic: false`.

A clone works as a job folder. Recorded paths start with `/SYNTHETIC/replica`, so the checks take the new place as a path map:

```bash
python check_job.py SYNTHETIC_COLLECTION/base/outputs/dialdet_tables/tables --rehearsal --path-map /SYNTHETIC/replica=$PWD/SYNTHETIC_COLLECTION
```

## The solver at the paper's size

`stress/` holds the allocation solver of the overlaid source on synthetic evidence of the size the paper reports, run by `scale_test/solver_stress_SYNTHETIC.py` of `main`. `paper` has 2,370 images, the size of the focal audit set, with a number of candidates drawn around 312 and cut at the limit of 500 (mean 299) and about two linked pairs per candidate. `hard` has 120 images at the candidate limit, with larger and more tangled components and a value that is not finite in a few images. The evidence is drawn at random with fixed seeds; nothing in it is fitted to the paper, and the outcome says nothing about the method.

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

Candidates, components and linked pairs follow the workload that Table F3 of the paper reports. The number of LPs does not: Table F3 gives a median of 6 LPs per image and 64 at the 99th percentile, and both sets need many more, so their times are not the times of the paper's workload.

Per set: `stress_rows.jsonl` with one row per image, `STRESS_SUMMARY.json`, `certificates/<image>.json` with the complete certificate of the solver, and `evidence/<image>.npz` with `q`, `r`, `mass`, `candidate_ids` and `budget` as the solver received them. Every stored certificate was checked again with the upstream independent checker, and 36 images were solved again from their stored evidence with the same result:

```bash
python scale_test/solver_stress_SYNTHETIC.py --dialdet Dial-Det --output SYNTHETIC_COLLECTION/stress/paper --verify --replay 24
```
