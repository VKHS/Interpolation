# DIAL-Det comparison and validation workspace

This is a **validation workspace, not a measured experimental release**. The paper-derived JSON contains printed aggregate values; the synthetic tools are software tests only, and nothing in them is fitted to the paper's numbers. Do not cite any of it as evidence of detection performance or upload it to the research artifact release as measurements.

## Contents

- `check_job.py`: runs every check of this workspace on one job folder and prints one summary.
- `tables_reference.json`: reported numerical targets; null denotes an unreported quantity.
- `check_tables.py`: checks actual table schema, five-seed means, direction of gains, completeness and reported values.
- `diagnostics_reference_bundle/check_diagnostics.py`: per-image schema, aggregate comparison and registered-run integrity checks.
- `diagnostics_reference_bundle/verify_run.py`: candidate/prediction/checkpoint hashes, roles, run layout, seeds and ablation configuration.
- `diagnostics_reference_bundle.zip`: the bundle folder as one file. `build_bundle_zip.py` rebuilds it, and the tests fail when it differs from the folder.
- `run_SYNTHETIC_fixture.py`: runs the pinned DIAL-Det implementation on independently generated synthetic candidates and writes a complete run tree in the layout of the real job, without fitting to published numerical targets.
- `scale_test/`: generator and verifier of a 310 MB synthetic file set for file-handling and schema tests.
- `tests/test_validation.py`: tests of all of the above.
- [Historical full-size synthetic stress test](https://github.com/VKHS/Interpolation/releases/tag/synthetic-benchmark-v1.0): 50,470,399 bytes compressed; made by the first generator and contains the old reference checker. Use current main for validation. The historical tag and release are intentionally preserved.

## What a correct run looks like

`tables/dialdet_tables_arrhenius.sh` in Dial-Det leaves this tree for the focal setting:

```
runs/crowdhuman_r50_fpn_focal/seed1 ... seed5/
    run/training/     training_summary.json, calibrated.pt
    run/inference/    predictions.jsonl, INFERENCE.json, evidence/, certificates/
    registered/       RUN.json
    diagnostics/      diagnostics.jsonl (one row per audit image: 2,370), DIAGNOSTICS.json
runs/mechanisms/no_rescue | no_transitivity | no_mass_loss/seed1/
    the same four folders, K = 100 only
runs/timing/crowdhuman_r50_fpn_focal/
    inference/, registered/, diagnostics/
tables/tables.json
```

The run is judged in two layers.

1. **Rows and run files.** This layer depends on no printed number and has to pass completely: the upstream tests, upstream `tools/audit_run.py` without failures, the identities of upstream `tools/dial_values.py`, and no exit code 2 from `check_job.py`. This is what a correct implementation must reach.
2. **Printed values.** Exit code 1 lists every printed value that differs from the measured one or cannot be computed. A difference is not an implementation error: the measured value is the result.

## Rehearse on synthetic data

The fixture shows every file of that tree and lets all checks run to the end before any real run exists. It uses the upstream test helper for evidence and the real allocation, diagnostics and table code. It does not use a trained model or real images; `training_summary.json` and `calibrated.pt` are labelled stand-ins, all timing fields are null, and its numbers say nothing about the paper's.

```bash
git clone https://github.com/VKHS/Dial-Det.git
git -C Dial-Det checkout 3957adbaa14c76ccfc11d37abcc5db88c3789d51
python -m pip install numpy scipy
python run_SYNTHETIC_fixture.py --dialdet ./Dial-Det --output SYNTHETIC_EXECUTED --images 12
python check_job.py SYNTHETIC_EXECUTED --rehearsal
```

`check_job.py` runs seven checks and prints one line for each: the six diagnostics modes (`full`, `budgets`, `timing`, `no_rescue`, `no_transitivity`, `no_mass_loss`) and the tables. Under a failed check it prints what failed. Its exit code is the highest of the seven, and the seven reports go to `validation_reports/`.

On the fixture every check ends with exit code 0 when rows, run files and hashes are consistent. `--rehearsal` accepts only runs marked synthetic, takes the population from the manifest and compares nothing with the printed values; it is never evidence. Without `--rehearsal` the same files are rejected with exit code 2. A wrong file for a mode, the same seed given twice, a changed prediction or candidate file, and a wrong training seed are each reported by name.

Each check can also be run alone:

```bash
R=SYNTHETIC_EXECUTED/runs
C="python diagnostics_reference_bundle/check_diagnostics.py"
$C $R/crowdhuman_r50_fpn_focal/seed1/diagnostics/diagnostics.jsonl --mode full --rehearsal
$C $R/crowdhuman_r50_fpn_focal/seed{1,2,3,4,5}/diagnostics/diagnostics.jsonl --mode budgets --rehearsal
$C $R/timing/crowdhuman_r50_fpn_focal/diagnostics/diagnostics.jsonl --mode timing --rehearsal
for v in no_rescue no_transitivity no_mass_loss; do $C $R/mechanisms/$v/seed1/diagnostics/diagnostics.jsonl --mode $v --rehearsal; done
python check_tables.py SYNTHETIC_EXECUTED/tables/tables.json --rehearsal
```

## Validate genuine results

Run the check where the job ran, so that every recorded path still exists. The job folder is the one that holds `runs/` and `tables/tables.json`:

```bash
python check_job.py /path/to/outputs/dialdet_tables/tables
```

Run upstream `tools/audit_run.py --root` on the same folder first. The checks need Python 3.9 or later and no other package.

For a copy of the job folder in another place, add `--path-map /original/root=/new/root`. The candidate manifest records every candidate file by its absolute path in the folder of the detector job, so a copy needs a second `--path-map` for that folder. The copy must hold the candidate files, the predictions and the training folders; the job's `_minimal.zip` does not.

In budgets mode pass the five distinct seed files. In timing and removal modes pass one file from the appropriate registered run. Exit 2 means invalid/incomplete inputs, a file that is missing or cannot be read, or provenance failure; exit 1 means missing/different numerical targets; exit 0 means the tested comparisons agreed. `--schema-only` skips provenance and is never evidence. Run layout is checked, but paths and hashes alone cannot prove authenticity; use the upstream audit and certificate replay. Timing and other modes are not interchangeable. This checker deliberately fails closed if sidecars or the original data are missing.

Printed values are compared at their printed precision. Differences of rounded Table 2 entries are compared within 0.015. Notes that exist only in the reference (`estimate_source`, `selection_source`) are not compared. Counts that the paper prints in thousands (oracle and corruption misses, the native decoder's allocation misses) are formed from the tables' own counts and rates. Two printed values have no comparison; `check_job.py` prints them, and each report of `check_tables.py` lists them under `without_comparison`.

## Scale test

```bash
python scale_test/generate_SYNTHETIC.py --out SYNTHETIC_SCALE --target-mb 300
python scale_test/verify_SYNTHETIC.py SYNTHETIC_SCALE
```

This writes 26 files of 2,370 rows, about 310 MB, for testing file handling at realistic size. Each row is an artificial image of symmetric blocks of 1–12 identical candidates and carries synthetic marks; the checker rejects every row. Certificate bounds, status and gate ratio were checked against the pinned Dial-Det solver on a sample of rows. The fields named in `placeholder_fields` hold fixed stand-in values, timing is null, and oracle and corruption outputs are absent. For what each field of a real row contains, use the rehearsal fixture, where the real code computes all of them. The archive of the historical release came from the first generator: its gate ratio differs from the solver's for images with fewer than 100 candidates.

## Tests

```bash
python -m unittest discover -s tests
DIALDET_CHECKOUT=./Dial-Det python -m unittest discover -s tests
```

The second form also runs the fixture and rehearses all six modes.

## What Dial-Det still has to produce

At the pinned commit the job does not yet produce five results that the paper prints. Until it does, a genuine run cannot end with exit code 0.

1. **30% corruption** (Sec. 3, Fig. 4a: +.66k, +.48k and +.83k misses). `CORRUPTION` in `tables/dialdet_tables_arrhenius.sh` stops at `0.2`; the same list stands in `configs/tables.json`. Submitting the job with `CORRUPTION="0 0.05 0.1 0.2 0.3"` adds the 30% records without a source change. Set it before the diagnostics stage first runs: a resubmission keeps finished diagnostics. Without it: exit code 2 in the `full` and `no_transitivity` modes, "30% corruption is missing".
2. **Groups of eight people** (Sec. 3, Fig. 4b: 89, 83 and 71%). The dense stage of the job calls `dial dense-groups` without `--sizes`, whose default is 2 to 6, and `dense_groups.sizes` in `configs/tables.json` is the same. Both need 8. Without it: exit code 1, `dense_groups.8` unavailable.
3. **Exact optimum obtained offline, 99.6% of audit images** (Table F2). `certificate_table` in `dialdet/tables.py` writes `exact_optimum`, the share of returned sets that are optimal among the images with an exact result. The printed value is the share of audit images whose exact problem was solved (`optimum_solved`). The tables need it as `offline_exact_solved_share`. Without it: exit code 1 in `check_tables.py`; `check_diagnostics.py` forms the share from the rows.
4. **6.0k misses of the native decoder** (Sec. 1). `setting_result` in `dialdet/tables.py` writes the pooled rate `r_N` and no count of annotated objects, so the total cannot be formed. Listed under `without_comparison`.
5. **.31 unmatched outputs per image removed by the price** (Sec. 3). The diagnostics stage of the job covers `no_rescue`, `no_mass_loss` and `no_transitivity`; the ρ = 0 run (`no_price`) has predictions and no diagnostics, so its difference to the full model is written nowhere. Listed under `without_comparison`.

These require genuine reruns and, for items 2 to 5, a source correction in Dial-Det. This workspace does not modify that repository, retag historical releases, or substitute generated values for unobserved metrics.

Source: [VKHS/Dial-Det](https://github.com/VKHS/Dial-Det).
