# DIAL-Det comparison and validation workspace

This is a **validation workspace, not a measured experimental release**. The paper-derived JSON contains printed aggregate values; the synthetic archive and executable fixture are software tests only. Do not cite either as evidence of detection performance or upload them to the research artifact release as measurements.

## Contents

- `tables_reference.json`: reported numerical targets; null denotes an unreported quantity.
- `check_tables.py`: checks actual table schema, five-seed means, direction of gains, completeness and reported values.
- `diagnostics_reference_bundle/check_diagnostics.py`: per-image schema, aggregate comparison and registered-run integrity checks.
- `diagnostics_reference_bundle/verify_run.py`: candidate/prediction/checkpoint hashes, roles, run layout, seeds and ablation configuration.
- `run_SYNTHETIC_fixture.py`: runs the pinned DIAL-Det implementation on independently generated synthetic candidates, without fitting to published numerical targets.
- [Historical full-size synthetic stress test](https://github.com/VKHS/Interpolation/releases/tag/synthetic-benchmark-v1.0): 50,470,399 bytes compressed; contains the old reference checker. Use current main for validation. The historical tag and release are intentionally preserved.

## Validate genuine results

Keep the original job directory structure and the candidate exports. Run upstream `tools/audit_run.py` against original job directories first. Then:

```bash
python check_tables.py /path/to/tables/tables.json --output tables_comparison.json
python diagnostics_reference_bundle/check_diagnostics.py /path/to/focal/seed1/diagnostics/diagnostics.jsonl --mode full --output focal_comparison.json
```

For relocated archives use `--path-map /original/root=/new/root` (repeat if needed). In budgets mode pass the five distinct seed files. In timing and removal modes pass one file from the appropriate registered run. Exit 2 means invalid/incomplete inputs or provenance failure; exit 1 means missing/different numerical targets; exit 0 means the tested comparisons agreed. `--schema-only` skips provenance and is never evidence. Run layout is checked, but paths and hashes alone cannot prove authenticity; use the upstream audit and certificate replay. Timing and other modes are not interchangeable. This checker deliberately fails closed if sidecars or the original data are missing.

## Generate a genuine software-test fixture (not a detector experiment)

```bash
git clone https://github.com/VKHS/Dial-Det.git
git -C Dial-Det checkout 3957adbaa14c76ccfc11d37abcc5db88c3789d51
python -m pip install -e ./Dial-Det
python run_SYNTHETIC_fixture.py --dialdet ./Dial-Det --output SYNTHETIC_EXECUTED --images 12
```

The fixture uses the upstream test helper and real allocation/diagnostics/table code. It does not use a trained model or real images. Upstream fixture timing placeholders are removed. A partial synthetic table is not expected to match the paper; it must not pass the empirical completeness checks.

## Known upstream gaps

30% corruption is absent from the default upstream configuration; the dense-group test stops at six rather than eight; the offline exact-solve rate must be separately computed using solved status over the audit population. These require genuine reruns and a source correction in Dial-Det. This workspace does not modify that repository, retag historical releases, or substitute generated values for unobserved metrics.

Source: [VKHS/Dial-Det](https://github.com/VKHS/Dial-Det).
