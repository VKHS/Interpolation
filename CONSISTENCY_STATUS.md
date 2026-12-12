# Consistency and release status

This document distinguishes verified repository corrections from empirical results that still require their original run records.

## Inventory conventions

The reading copy on main before these documentation changes had 1,199 tracked files occupying 21,168,285 bytes (21.2 decimal MB). The earlier 28 MB description referred to allocated disk space rather than Git file contents. FILES.json reports 53,414 files and 4,776,361,836 bytes in its inventory, with 9,000 individually listed files and 778 grouped per-image folders. The full-job count of 54,157 includes 743 staging copies in minimal/. The full archive and historical branches remain byte-preserved; this note supersedes their older inventory wording.

## Manuscript alignment

- Main text and Table F3 report 3.65 ms mean decoding, 1.55 ms allocation, and 8.40 ms p99 on an A100 and one CPU core. These are manuscript targets, not verified by the synthetic execution. The stress workload requires 87 median LP solves versus 6 in Table F3. Do not equate its times with manuscript latency. The original timing records, exact source and environment are needed to verify or correct the manuscript claim.
- Table F2 reports 99.6% offline exact optima. The overlay separates integer-bound proof from MILP termination within numerical tolerance. The original per-image records are needed to establish which definition and denominator support the printed number. Do not describe a tolerant MILP incumbent as an exact integer proof.
- Historical release synthetic-benchmark-v1.0 is a superseded analytical fixture with known incompatibilities. See ARTIFACT_RELEASE_NOTES.md for the pinned executed collection. The old tag, duplicate draft and actual release title require GitHub release controls; changing repository documentation does not modify them.
- No synthetic output substitutes for original real-benchmark records, and no printed manuscript value has been altered to force numerical agreement.

## Licence

The repository-owned software and associated documentation are distributed under the MIT licence in LICENSE, consistent with the upstream Dial-Det licence. Third-party dependencies and any externally licensed materials retain their own terms. This does not grant rights to real dataset images or annotations.
