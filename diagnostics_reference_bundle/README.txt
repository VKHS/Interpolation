DIAL-Det diagnostics comparison reference — NOT experimental evidence

The JSONL example is one hand-written illustrative schema row. It was not
produced by the DIAL-Det model, and its values are not estimates of your
per-image measurements. Never deposit it as empirical evidence or append it
to your experimental records. The published targets file transcribes aggregate
values from the paper; it cannot reconstruct individual measured rows.

Source: uploaded DIAL-Det main paper page 4 and appendix Tables F2–F5
(pp. 18–19); current VKHS/Dial-Det dialdet/diagnostics.py, dialdet/tables.py,
configs/tables.json and dialdet/audit_bound.py.

Run with Python 3.8+ (3.8 requires statistics.fmean, which is available).
No third-party packages are required. Keep targets JSON alongside checker.

  python check_diagnostics.py /path/seed1/diagnostics.jsonl --mode full
  python check_diagnostics.py /path/timing/diagnostics.jsonl --mode timing
  python check_diagnostics.py /path/no_rescue/diagnostics.jsonl --mode no_rescue
  python check_diagnostics.py /path/no_transitivity/diagnostics.jsonl --mode no_transitivity
  python check_diagnostics.py /path/no_mass_loss/diagnostics.jsonl --mode no_mass_loss
  python check_diagnostics.py /path/seed1/diagnostics.jsonl /path/seed2/diagnostics.jsonl /path/seed3/diagnostics.jsonl /path/seed4/diagnostics.jsonl /path/seed5/diagnostics.jsonl --mode budgets

Use --output to choose a different report filename. The example report is an
intentional one-row demonstration and is not a real dataset comparison.
The script flags missing budgets, invalid counts, repeated IDs within each
file, matching/certificate inconsistencies and unexpected population sizes.
It computes weighted aggregate statistics and compares to displayed rounding.
The full mode uses the deployed seed; timing uses the separate timing run;
budgets uses all five seeds on the same audit population. Verify the actual
seed identifiers and image ID sets against original manifests separately.

The diagnostic file has one record per image, not one row per budget. It is
not a substitute for predictions.jsonl, frozen candidate inputs, independent
certificate replay or actual run provenance. The checker does not run models
or replay certificates. Optional oracle/corruption fields require the matching
execution flags. Paper reports 30% corruption, current config stops at 20%;
missing 30% is reported unavailable, not fabricated. AP values cannot be
reconstructed from diagnostics alone. The code reports offline exact-solved
share separately from the repository's returned-optimal statistic. It does
not resolve a discrepancy between the original manuscript and code.
