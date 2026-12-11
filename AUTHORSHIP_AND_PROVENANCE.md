# Research project and artifact provenance

**Project maintainer:** [Abdolvahab Khalili Sadaghiani (VKHS)](https://github.com/VKHS).

The project owner reports executing the reference experiments on their server. The published logs, training records, checkpoint inventories and solver certificates document the workflow. These are execution-generated software-validation artifacts, rather than manually populated manuscript values.

Synthetic describes the candidate inputs and annotations; it does not imply that the software was not executed or that the project was not maintained by the researcher. The original source and input provenance remain intact. These runs are not measured results on the real COCO, CrowdHuman or CityPersons populations.

| Collection | Purpose |
|---|---|
| [Executed reference experiments](executed_reference_experiments/) | Actual software execution on synthetic inputs |
| [Complete reference collection](https://github.com/VKHS/Interpolation/tree/synthetic-replica-full) | Original synthetic-run checkpoints, arrays, certificates and readable exports |
| [Reference archives](https://github.com/VKHS/Interpolation/tree/synthetic-replica-archive) | Complete synthetic-run archive |
| [Numerical manuscript reference](tables_reference.json) | Transcribed comparison targets, not measurements |
| [Diagnostics reference](diagnostics_reference_bundle/) | Schema examples and validation tools |
| [Solver stress tests](scale_test/) | Executed synthetic solver workloads and scale fixtures |

The original run filenames, provenance flags, checksums and branch history are preserved. Maintainer attribution does not replace the authorship or licensing notices of the upstream software or other components.
