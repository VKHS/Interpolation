DIAL-Det diagnostics comparison reference — NOT experimental evidence

Files
  check_diagnostics.py                  row checks, run-file checks and comparison with the printed values
  verify_run.py                         the run-file checks used by the checker
  published_diagnostics_targets.json    values printed in the paper, each with its printed rounding
  diagnostics_SCHEMA_EXAMPLE.jsonl      one hand-written row that shows the fields
  example_comparison_NOT_MEASURED.json  the checker's report on that one row

The JSONL example is one hand-written illustrative schema row. It was not
produced by the DIAL-Det model, and its values are not estimates of your
per-image measurements. Never deposit it as empirical evidence or append it
to your experimental records. The published targets file transcribes aggregate
values from the paper; it cannot reconstruct individual measured rows.

Source of the targets: DIAL-Det main paper page 4 and appendix Tables F2–F5
(pp. 18–19); VKHS/Dial-Det dialdet/diagnostics.py, dialdet/tables.py,
configs/tables.json and dialdet/audit_bound.py.

Run with Python 3.9+. No third-party packages are required. Keep the two
scripts and the targets file together, and keep the job's folder structure:
RUNS is the runs folder written by tables/dialdet_tables_arrhenius.sh.

  python check_diagnostics.py RUNS/crowdhuman_r50_fpn_focal/seed1/diagnostics/diagnostics.jsonl --mode full
  python check_diagnostics.py RUNS/timing/crowdhuman_r50_fpn_focal/diagnostics/diagnostics.jsonl --mode timing
  python check_diagnostics.py RUNS/mechanisms/no_rescue/seed1/diagnostics/diagnostics.jsonl --mode no_rescue
  python check_diagnostics.py RUNS/mechanisms/no_transitivity/seed1/diagnostics/diagnostics.jsonl --mode no_transitivity
  python check_diagnostics.py RUNS/mechanisms/no_mass_loss/seed1/diagnostics/diagnostics.jsonl --mode no_mass_loss
  python check_diagnostics.py RUNS/mechanisms/no_price/seed1/diagnostics/diagnostics.jsonl --mode no_price --paired RUNS/crowdhuman_r50_fpn_focal/seed1/diagnostics/diagnostics.jsonl
  python check_diagnostics.py RUNS/crowdhuman_r50_fpn_focal/seed1/diagnostics/diagnostics.jsonl RUNS/crowdhuman_r50_fpn_focal/seed2/diagnostics/diagnostics.jsonl RUNS/crowdhuman_r50_fpn_focal/seed3/diagnostics/diagnostics.jsonl RUNS/crowdhuman_r50_fpn_focal/seed4/diagnostics/diagnostics.jsonl RUNS/crowdhuman_r50_fpn_focal/seed5/diagnostics/diagnostics.jsonl --mode budgets

What is checked
  Rows       one record per image: repeated IDs, counts, component partition,
             certificate status against its bounds and the 1.5% gate, the
             exact-solution fields in either form (pinned commit: all four or
             none, and in agreement; overlay: request, attempt and solved
             flags, result fields exactly when optimum_solved is true, the
             source of the optimum against the bounds, the optimum not below
             the offline incumbent and neither above the upper bound, and the
             kind of proof where the overlay records it: optimum_proof is
             integer_bounds with tolerance 0 exactly when the optimum equals
             the integer upper bound, otherwise milp_tolerance with the
             solver's tolerance in grid units; an image without an
             established optimum carries neither field), the oracle exact flag,
             matching bound, the five budgets (full and budgets modes; in the
             other modes the budgets that the run holds), oracle and
             corruption outcomes against the deployed matching, timing values.
  Run files  DIAGNOSTICS.json, registered/RUN.json, INFERENCE.json, the
             candidate manifest, every audit candidate file, predictions.jsonl
             and the training summary: hashes, audit image IDs, 2,370 images,
             seed, folder of the run, budgets, solver constants, and the loss
             settings of the three removals. In budgets mode: five different
             seeds on one candidate manifest, no file given twice. In no_price
             mode: rho = 0 with the other solver constants of the full model,
             the checkpoint of the full model of the same seed, and a paired
             file of the same seed, candidate manifest and checkpoint.
  Values     aggregates of the rows against the printed values, each within
             half of its last printed digit. In no_price mode: unmatched
             outputs per image (selected minus maximum matching at K = 100),
             the rho = 0 run minus the full model.

Exit codes
  2  invalid or incomplete rows, a file that is missing or cannot be read,
     or run files that do not agree
  1  rows and run files are in order; a printed value differs or cannot be computed
  0  every tested comparison agrees

A difference from a printed value is not an implementation error. Rows and
run files in order (no exit code 2) is what a correct run must reach; the
measured values are then the result.

Options
  --output FILE      report file (default diagnostics_comparison.json)
  --path-map OLD=NEW for a job folder moved to another root; may be repeated.
                     The candidate manifest records every candidate file by
                     its absolute path in the folder of the detector job, so a
                     moved copy needs a second --path-map for that folder.
  --paired FILE      with --mode no_price: diagnostics.jsonl of the full
                     model of the same seed
  --schema-only      row checks only, no run files; never evidence
  --rehearsal        for a synthetic run made by run_SYNTHETIC_fixture.py or
                     run_SYNTHETIC_replica.py:
                     every row and the run files must be marked synthetic,
                     the population is the manifest's audit list, and no
                     comparison with printed values is made. Exit code 0 means
                     rows and run files are consistent. Never evidence.

Limits
  The checker reads files; it does not run models or replay certificates.
  Agreement of hashes and values cannot prove authenticity: run the upstream
  tools/audit_run.py on the original job folders as well. The diagnostic file
  is not a substitute for predictions.jsonl, frozen candidate inputs or run
  provenance. Timing is comparable only on the same hardware and protocol. AP
  values cannot be reconstructed from diagnostics. The paper reports 30%
  corruption. At the pinned commit the upstream configuration stops at 20%,
  and the job writes no diagnostics of the rho = 0 run; the overlay of the
  workspace adds both. A run without the 30% records is reported as
  incomplete, not filled in. The offline exact-solved share is computed from
  the solved status over all audit images and reported separately from the
  upstream returned-optimal statistic.
