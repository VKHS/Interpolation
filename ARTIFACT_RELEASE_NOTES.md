# DIAL-Det — End-to-End Reference Execution (Synthetic Inputs)

**Release status:** prepared release notes, not a published GitHub release. Proposed new tag: `executed-reference-v1.0`.

This collection records the actual execution of all thirteen stages of the corrected DIAL-Det tables workflow on synthetic candidate inputs and annotations. It is a software-validation artifact, not a reproduction of the manuscript's real-dataset performance. The source of the experiment is the pinned DIAL-Det implementation with the eight-file overlay.

## Immutable references

- [DIAL-Det base source](https://github.com/VKHS/Dial-Det/tree/3957adbaa14c76ccfc11d37abcc5db88c3789d51)
- [Validation source and overlay](https://github.com/VKHS/Interpolation/tree/7d1b7014583a2425714db34c44954d2e7cea754d)
- [Complete execution and readable exports](https://github.com/VKHS/Interpolation/tree/ad637c7c25b0fcb7f9ed6674e892ceda31ab4bc6)
- [Original split job archives and SHA-256 manifest](https://github.com/VKHS/Interpolation/tree/05686f33b0f1a16e3730161067744fddf90a5011)
- [Certificate verification report](https://github.com/VKHS/Interpolation/blob/7d1b7014583a2425714db34c44954d2e7cea754d/executed_synthetic_replica/validation_reports/every_certificate_checked.json)

## Scope and reported verification

The job contains 54,157 files including 743 staging copies in `minimal/` (53,414 excluding those copies) (approximately 4.78 GB), 480 checkpoints, 38,352 certificates, 5,392 evidence arrays, sixteen settings and five encoder seeds. The deposited report records 38,352 of 38,352 stored job certificates accepted by the upstream checker. The audit reports 1,380 passes, 527 warnings and no failures. The separate solver stress collection contains 2,370 normal-profile and 120 hard-profile synthetic cases. The full collection, including readable exports and stress data, is documented at approximately 13.6 GB. These are counts from the published collection and reports, not a new independent execution or checksum audit.

The end-to-end run uses 32 focal audit images and approximately 18 candidates per image. The separate full-size stress workload has about 299 candidates per image and 87 median LP solves versus 6 reported in the manuscript. CPU timings from these workloads do not reproduce the manuscript's latency. The risk report explicitly marks the synthetic population ineligible for a risk certificate. Numerical agreement with the manuscript requires genuine measured benchmark outputs.

## Archive identity

The original job archive and minimal archive can be reconstructed or retrieved from the pinned archive commit. Verify against its SHA256SUMS before publishing.

| File | SHA-256 |
|---|---|
| SYNTHETIC_dialdet_tables_tables_manual_full.zip | 4c727fcc9bd6e937154dac6c6dafdcb49a9e451faed2de622e53b55704aed1ab |
| SYNTHETIC_dialdet_tables_tables_manual_minimal.zip | ba08837cc4ebeaf383a558c7d37e201a9e3dd56a5109c654a66ff706e80d055a |

The archive is the original job output, not the entire 13.6 GB collection. The pinned full-collection link supplies the additional inputs, readable exports and stress outputs.

## Historical artifact

The old release `synthetic-benchmark-v1.0` remains at commit `4de5267f635bcc97dcd10f14194805a927d56f76` and is superseded for software-validation purposes. It consists of analytical synthetic block fixtures for schema and I/O testing; the solver did not run, timing is null, three stand-in fields are undeclared, and the gate-ratio formula differs for fewer than 100 candidates. The current scale verifier rejects it. It supports no manuscript claim. Recommended historical release title: **DIAL-Det — Legacy Analytical Diagnostics Fixtures (Superseded)**.

No existing tag, archive, numerical output or provenance field is changed by these notes.
