# DIAL-Det comparison and validation workspace

This is a **validation workspace, not a measured experimental release**. The paper-derived JSON contains printed aggregate values; the synthetic tools are software tests only, and nothing in them is fitted to the paper's numbers. Do not cite any of it as evidence of detection performance or upload it to the research artifact release as measurements.

## Contents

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

1. **Rows and run files.** This layer depends on no printed number and has to pass completely: the upstream tests, upstream `tools/audit_run.py` without failures, the identities of upstream `tools/dial_values.py`, and no exit code 2 from `check_diagnostics.py` in its six modes or from `check_tables.py`. This is what a correct implementation must reach.
2. **Printed values.** Exit code 1 lists every printed value that differs from the measured one or cannot be computed. A difference is not an implementation error: the measured value is the result.

## Rehearse on synthetic data

The fixture shows every file of that tree and lets all checks run to the end before any real run exists. It uses the upstream test helper for evidence and the real allocation, diagnostics and table code. It does not use a trained model or real images; `training_summary.json` and `calibrated.pt` are labelled stand-ins, all timing fields are null, and its numbers say nothing about the paper's.

```bash
git clone https://github.com/VKHS/Dial-Det.git
git -C Dial-Det checkout 3957adbaa14c76ccfc11d37abcc5db88c3789d51
python -m pip install numpy scipy
python run_SYNTHETIC_fixture.py --dialdet ./Dial-Det --output SYNTHETIC_EXECUTED --images 12

R=SYNTHETIC_EXECUTED/runs
C="python diagnostics_reference_bundle/check_diagnostics.py"
$C $R/crowdhuman_r50_fpn_focal/seed1/diagnostics/diagnostics.jsonl --mode full --rehearsal
$C $R/crowdhuman_r50_fpn_focal/seed{1,2,3,4,5}/diagnostics/diagnostics.jsonl --mode budgets --rehearsal
$C $R/timing/crowdhuman_r50_fpn_focal/diagnostics/diagnostics.jsonl --mode timing --rehearsal
for v in no_rescue no_transitivity no_mass_loss; do $C $R/mechanisms/$v/seed1/diagnostics/diagnostics.jsonl --mode $v --rehearsal; done
python check_tables.py SYNTHETIC_EXECUTED/tables/tables.json --rehearsal
```

Each command ends with exit code 0 when rows, run files and hashes are consistent. `--rehearsal` accepts only runs marked synthetic, takes the population from the manifest and compares nothing with the printed values; it is never evidence. Without `--rehearsal` the same files are rejected with exit code 2. A wrong file for a mode, the same seed given twice, a changed prediction or candidate file, and a wrong training seed are each reported by name.

## Validate genuine results

Keep the original job directory structure and the candidate exports. Run upstream `tools/audit_run.py` against original job directories first. Then run the commands of the rehearsal without `--rehearsal` on the job's `runs` folder and `tables/tables.json`.

For relocated archives use `--path-map /original/root=/new/root` (repeat if needed). In budgets mode pass the five distinct seed files. In timing and removal modes pass one file from the appropriate registered run. Exit 2 means invalid/incomplete inputs or provenance failure; exit 1 means missing/different numerical targets; exit 0 means the tested comparisons agreed. `--schema-only` skips provenance and is never evidence. Run layout is checked, but paths and hashes alone cannot prove authenticity; use the upstream audit and certificate replay. Timing and other modes are not interchangeable. This checker deliberately fails closed if sidecars or the original data are missing.

Printed values are compared at their printed precision. Differences of rounded Table 2 entries are compared within 0.015. Notes that exist only in the reference (`estimate_source`, `selection_source`) are not compared.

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

## Known upstream gaps

30% corruption is absent from the default upstream configuration; the dense-group test stops at six rather than eight; the offline exact-solve rate must be separately computed using solved status over the audit population. Until these are corrected, a genuine run ends with exit code 2 in the `full` and `no_transitivity` modes and with exit code 1 in `check_tables.py`. The upstream tables do not carry three printed quantities, which therefore have no comparison here: the native decoder's 2.85k allocation misses and 6.0k total misses, and the .31 unmatched outputs per image removed by the price. These require genuine reruns and a source correction in Dial-Det. This workspace does not modify that repository, retag historical releases, or substitute generated values for unobserved metrics.

Source: [VKHS/Dial-Det](https://github.com/VKHS/Dial-Det).
