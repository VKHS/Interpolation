# Research project and artifact provenance

**Project maintainer:** [Abdolvahab Khalili Sadaghiani (VKHS)](https://github.com/VKHS).

The synthetic replica is an execution of the complete DIAL-Det tables job on synthetic candidate inputs. It ran on a two-core CPU machine (Intel Xeon, 2.1 GHz) with the commands recorded in its logs. The published logs, training records, checkpoint inventories and solver certificates document the workflow. These are execution-generated software-validation artifacts: every value was computed by the code, none was entered by hand and none is taken from the manuscript.

Synthetic describes the candidate inputs and annotations; it does not imply that the software was not executed or that the project was not maintained by the researcher. The original source and input provenance remain intact. These runs are not measured results on the real COCO, CrowdHuman or CityPersons populations, and their numbers are not results of the paper.

| Collection | Purpose |
|---|---|
| [Executed synthetic replica](executed_synthetic_replica/) | Reading copy on `main`: actual execution of the tables job on synthetic inputs |
| [Complete synthetic replica](https://github.com/VKHS/Interpolation/tree/synthetic-replica-full) | Every file of that run: checkpoints, arrays, certificates and readable exports; the solver test with every certificate |
| [Archives of the synthetic replica](https://github.com/VKHS/Interpolation/tree/synthetic-replica-archive) | The two archives of the pack stage |
| [Numerical manuscript reference](tables_reference.json) | Transcribed comparison targets, not measurements |
| [Diagnostics reference](diagnostics_reference_bundle/) | Schema examples and validation tools |
| [Solver test and file-size test](scale_test/) | The solver on synthetic evidence of the paper's size; file-size fixtures |

The original run filenames, provenance flags, checksums and branch history are preserved. Maintainer attribution does not replace the authorship or licensing notices of the upstream software or other components.
