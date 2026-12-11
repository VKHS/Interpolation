> SYNTHETIC rehearsal output of run_SYNTHETIC_replica.py. Not a result of the paper.

# DIAL-Det tables

## Table 1. DIAL-Det S against the tuned local rule L on the same evidence

| Dataset | Detector | r_N % | Native | L | S | Δ100 ± w | Holm | Δ10 | Holm |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| COCO | YOLOv8n | 10.6 | 76.13 | 74.36 | 74.93 | .57 ± 1.34 |  | .80 |  |
| COCO | YOLOv12-L | 7.1 | 78.14 | 74.26 | 72.84 | −1.42 ± 3.03 |  | 1.11 |  |
| COCO | YOLO26s O2M | 10.1 | 73.87 | 68.53 | 66.69 | −1.84 ± 2.12 |  | −1.02 |  |
| COCO | Faster R-CNN | 12.3 | 74.31 | 75.46 | 74.08 | −1.38 ± 2.17 |  | 1.01 |  |
| COCO | Faster R-CNN, HP | 30.8 | 62.48 | 70.67 | 66.98 | −3.69 ± 3.95 |  | 2.27 |  |
| COCO | D-FINE-L° | .0 | 77.00 | 71.01 | 70.60 | −.40 ± 1.10 |  | .07 |  |
| COCO | DEIM-L° | .0 | 79.09 | 71.10 | 70.79 | −.31 ± 2.07 |  | .18 |  |
| COCO | DEIMv2-S° | .0 | 79.76 | 72.13 | 71.47 | −.66 ± 1.83 |  | −.62 |  |
| COCO | DINO-R50° | .0 | 76.02 | 72.20 | 69.27 | −2.93 ± 3.40 |  | 3.87 |  |
| COCO | YOLO26s O2O° | .0 | 79.00 | 73.07 | 70.69 | −2.37 ± 4.27 |  | 2.43 |  |
| CrowdHuman | R50-FPN (focal) | 25.8 | 70.82 | 92.08 | 88.84 | −3.24 ± 2.60 |  | −2.12 |  |
| CrowdHuman | R50-FPN, 8k | 25.7 | 70.54 | 92.65 | 89.30 | −3.34 ± 1.85 | ✓ | .15 |  |
| CrowdHuman | DINO-R50° | .0 | 85.67 | 88.09 | 85.85 | −2.24 ± 2.83 |  | −.03 |  |
| CrowdHuman | CrowdDet | 20.0 | 76.57 | 87.55 | 88.42 | .87 ± 2.48 |  | 3.66 |  |
| CrowdHuman | DDQ-DETR° | .0 | 86.92 | 86.91 | 87.13 | .21 ± 4.37 |  | 5.60 |  |
| CityPersons | R50-FPN | 27.3 | 31.29 | 31.61 | 47.46 | −15.85 ± 11.32 |  | −12.12 |  |

Metrics: AP (COCO), AP50 (CrowdHuman), MR−2 (CityPersons, Δ = L − S). ° one-to-one detector. Pooled one-to-one COCO Δ100: −1.34 ± 1.24.

## Table 2. Decoders on frozen candidates

| Evidence | Decoder | AP50 frozen | AP50 own | MR−2 | JI | ms | COCO v8n | COCO FR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| native | Greedy NMS, tuned | 91.91 | – | 35.34 | 81.23 | .11 | 73.55 | 73.70 |
| native | Soft-NMS | 88.63 | 86.69 | 47.06 | 69.90 | .18 | 74.46 | 73.76 |
| native | DIoU-NMS | 91.75 | – | 36.01 | 79.38 | .15 | 73.55 | 73.93 |
| native | CP-Cluster | 88.62 | 91.18 | 45.56 | 66.76 | .16 | 78.07 | 77.43 |
| own | IoU-calibration | 87.67 | 92.55 | 46.49 | 75.58 | .13 | 75.42 | 73.20 |
| own | Seq2Seq-NMS | 88.25 | – | 46.44 | 68.62 | .60 | – | – |
| own | ASA-NMS | 91.50 | – | 36.91 | 80.33 | .07 | 78.11 | 76.92 |
| own | Appearance QUBO | 93.40 | – | 6.95 | 93.94 | .38 | 75.92 | 76.36 |
| ours | Local rule L | 92.08 | – | 21.78 | 88.37 | 3.70 | 74.36 | 75.46 |
| ours | ASA-NMS* | 90.07 | – | 14.19 | 89.35 | 3.71 | 74.16 | 72.60 |
| ours | DPP-MAP* | 89.08 | – | 40.65 | 74.61 | 3.92 | 72.75 | 73.22 |
| ours | DIAL-Det S | 88.84 | 70.95 | 44.19 | 77.94 | 65.32 | 74.93 | 74.08 |

CrowdHuman focal audit, K = 100, 5 seeds; External family: 2 of 11 DIAL-Det contrasts survive Holm.

## Table F1. Risk audit, complete policy

| Risk | n | mean | s² | U | target | audit |
|---|---|---:|---:|---:|---:|---:|
| Waste, all | 800 | .024 | .0004 | .049 | .05 | .041 |
| Shortfall, all | 800 | .003 | .0004 | .028 | .10 | .009 |
| Shortfall, HP | 160 | .005 | .0006 | .123 | – | .011 |

Selected (ρ, λ) = (.02, 2.0); feasible configurations: 6.

## Table F2. Certificate statistics on the audit split

| Quantity | Population | Value |
|---|---|---:|
| Rounded optimum | audit images | 78.1% |
| Certified within the gate | audit images | .0% |
| Uncertified, S returned | audit images | 21.88% |
| Fallback to L | audit images | .00% |
| Gate ratio p50 / p90 / p99 | images not rounded optima | 15.21 / 30.42 / 33.8% |
| Exact optimum established offline (equal bounds or MILP) | all audit images | 100.0% |
| Returned set optimal | images with proven exact optimum | 100.0% |
| Certified gap vs. true gap, median | certified images | – vs. –% |
| Returned set optimal | uncertified images | 100% |
| Miss bound (C.6) non-vacuous | audit images with Q > 0 | 65.6% |
| Miss bound vs. realized misses, mean | audit images | 4.5 vs. .06 |

## Table F3. Workload and latency, focal setting, audit split

| Quantity | Value |
|---|---|
| Candidates N: mean / p99 | 18 / 37 |
| Support edges, overlap / rescue: mean | 61 / 17 |
| Retained edges per candidate | 1.9 |
| Components per image: mean | 8 |
| Component size, candidate-weighted median | 3 |
| Largest component: median / p99 | 5 / 24 |
| Enumerated: components / candidates | 97.1 / 77% |
| Images with a component split | .0% |
| LPs per image: median / p99 | 0 / 24 |
| Support / encoder / transfer (ms, mean) | .78 / 2.76 / .07 |
| Allocation / checking (ms, mean) | 41.85 / 23.94 |
| Total (ms): mean / p99 / max | 69.40 / 350.52 / 353.6 |
| Share above the 8 ms soft target | 40.6% |

32 timed images.

## Table F4. Identity-evidence diagnostics (%, log-mass error in nats)

| Model | pair recall | fragment. | bridging | merges | splits | |e_u| p50 / p90 | mass-robust |
|---|---|---:|---:|---:|---:|---:|---:|
| Full model | 100.0 | 3.9 | 32.0 | 12.3 | 18.0 | .21 / .55 | 92.3 |
| -R, no rescue branch | 100.0 | .7 | 32.1 | 15.4 | 4.6 | .13 / .59 | 92.7 |
| -T, gamma = 0 | 100.0 | 2.6 | 31.8 | 13.5 | 16.2 | .20 / .56 | 93.7 |
| -M, beta = 0 | 100.0 | 5.2 | 34.5 | 9.7 | 23.1 | .22 / .61 | 94.6 |

## Table F5. Budget sweep with evidence fixed

| K | H > K % | |S| = K % | admissions % | replacements % | replacement share % | refill % | ΔAP50 CrowdHuman | ΔAP COCO-HP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 10 | 15.6 | 52.5 | .41 | 4.57 | 92 | 96 | −2.12 | 2.27 |
| 25 | .0 | .6 | .86 | .00 | 0 | 77 | −3.24 | −2.00 |
| 50 | .0 | .0 | .86 | .00 | 0 | 77 | −3.24 | −3.69 |
| 100 | .0 | .0 | .86 | .00 | 0 | 77 | −3.24 | −3.69 |
| 200 | .0 | .0 | .86 | .00 | 0 | 77 | −3.24 | −3.69 |

Admissions and replacements as % of ΣQ; pooled over the five seeds.

## Table F6. Focal CrowdHuman R50-FPN by encoder seed (AP50)

| Seed | L | S | Δ100 | Δ10 |
|---|---|---:|---:|---:|
| 1 | 92.80 | 87.39 | −5.40 | −2.96 |
| 2 | 91.44 | 87.72 | −3.71 | −2.85 |
| 3 | 91.42 | 88.47 | −2.94 | −1.84 |
| 4 | 91.48 | 90.20 | −1.28 | −1.76 |
| 5 | 93.28 | 90.41 | −2.87 | −1.20 |
| mean | 92.08 | 88.84 | −3.24 | −2.12 |
| SD | .89 | 1.39 | 1.50 | .76 |

L is tuned per seed on development.

## Mechanism cells (focal AP50, K = 100, five-seed mean)

| Cell | AP50 |
|---|---|
| F_S_on | 88.84 |
| F_G_on | 88.32 |
| Q_S_on | 91.05 |
| Q_G_on | 90.84 |
| F_S_off | 89.35 |
| F_G_off | 88.47 |
| Q_S_off | 91.65 |
| Q_G_off | 91.55 |
| R | 88.16 |
| T | 88.28 |
| A | 88.42 |
| N | 88.79 |
| P | 88.91 |

F/Q objective, S/G search, on/off mass loss.

## Mechanism family (Table E3), paired crossed bootstrap

| Contrast | ΔAP50 | w | Holm |
|---|---|---:|---:|
| full objective F over quadratic Q | −2.21 | 1.93 |  |
| Algorithm 1 search over greedy | .52 | 1.05 |  |
| mass loss, under F | −.51 | 1.29 |  |
| mass loss, under Q | −.60 | 1.79 | – |
| interaction | .09 | 1.63 |  |
| -R, no rescue branch | .68 | 2.79 |  |
| -T, gamma = 0 | .56 | 1.67 |  |
| -N, mu = 1, eta retuned | .05 | .70 |  |
| -P, rho = 0 | −.08 | .75 |  |
| -A, no appearance | .42 | 2.27 |  |
| -M, beta = 0 | −.51 | 1.27 | – |

– marks a reported contrast outside the family.

## Oracle sequence: allocation shortfall Q − C

| Evidence | Q − C | (Q − C)/Q % |
|---|---|---:|
| learned evidence | 2 | .96 |
| oracle quality | 1 | .48 |
| identity oracle in support | 2 | .96 |
| identity oracle | 2 | .96 |
| both oracles | 1 | .48 |
| both + exact search | 1 | .48 |

Geometry and scores fixed; deployed encoder.

## Corruption test: Q − C (pooled shortfall %), kind@share

| Corruption | deployed | gamma_zero |
|---|---|---:|
| bridging@0 | 2 (.96%) | 3 (1.44%) |
| bridging@0.05 | 2 (.96%) | 3 (1.44%) |
| bridging@0.1 | 2 (.96%) | 3 (1.44%) |
| bridging@0.2 | 3 (1.44%) | 4 (1.91%) |
| bridging@0.3 | 4 (1.91%) | 6 (2.87%) |
| fragmentation@0 | 2 (.96%) | 3 (1.44%) |
| fragmentation@0.05 | 2 (.96%) | 3 (1.44%) |
| fragmentation@0.1 | 2 (.96%) | 3 (1.44%) |
| fragmentation@0.2 | 2 (.96%) | 3 (1.44%) |
| fragmentation@0.3 | 1 (.48%) | 3 (1.44%) |

## Clone test: ΔAP50 against one copy

| Variant | b = 1 | b = 2 | b = 4 | b = 8 |
|---|---|---:|---:|---:|
| unnormalized coverage | +.00 | −.97 | −4.28 | −6.23 |
| no mass loss | +.00 | −1.97 | −3.73 | −5.71 |
| DIAL-Det | +.00 | −.97 | −3.14 | −4.09 |

## Dense-group test: share of the b persons matched, %

| Method | b = 2 | b = 3 | b = 4 | b = 5 | b = 6 | b = 7 | b = 8 |
|---|---|---:|---:|---:|---:|---:|---:|
| DIAL-Det S | 98.3 | 100.0 | 100.0 | 94.0 | 100.0 | 100.0 | 97.5 |
| Greedy NMS, tuned | 91.7 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| Soft-NMS | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| DIoU-NMS | 91.7 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| CP-Cluster | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| IoU-calibration | 83.3 | 88.9 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| Seq2Seq-NMS | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| ASA-NMS | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| Appearance QUBO | 100.0 | 100.0 | 100.0 | 90.0 | 91.7 | 92.9 | 87.5 |
| Local rule L | 88.3 | 84.4 | 95.0 | 90.0 | 98.3 | 98.6 | 91.2 |
| ASA-NMS* | 86.7 | 73.3 | 90.0 | 78.0 | 98.3 | 91.4 | 81.2 |
| DPP-MAP* | 98.3 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| groups | 6 | 3 | 2 | 2 | 2 | 2 | 2 |

## Heterogeneity: recovered rate r_L − r_S on r_N

| Quantity | Value | Interval |
|---|---|---:|
| slope through the origin | .025 | [−.082, .134] |
| Pearson r | .12 |  |
| without coco_faster_rcnn_hp | .074 | r = .39 |
| crowdhuman_r50_fpn_focal predicted / observed | .49 / 1.34 | [−5.75, 6.74] |

20,000 bootstrap replicates over settings.

## Table E3. Test families; Holm at α = .05 within each family

| Family | Tests | Members |
|---|---|---:|
| Allocation | 16 | S - L at K = 100, one per setting of Table 1 |
| Budget | 16 | S - L at K = 10, one per setting |
| Mechanism | 9 | objective, search and mass-loss contrasts and their interaction (factorial); removals R, T, N, P, A |
| External | 11 | DIAL-Det against each re-run decoder of Table 2 |
| Pooled one-to-one | 1 | mean of the five one-to-one COCO contrasts |

From configs/tables.json.

## Table E2. Development grids

| Decoder | Configurations | Grid |
|---|---|---:|
| Greedy NMS | 24 | iou_threshold ∈ {.300, .350, .400, .450, .500, .550, .600, .650, .700, .750, .800, .850}; score_floor ∈ {.001, .050} |
| Soft-NMS | 24 | score_floor ∈ {.001, .010, .050}; sigma ∈ {.100, .200, .300, .400, .500, .600, .700, .800} |
| DIoU-NMS | 24 | distance_exponent ∈ {.600, 1.000}; iou_threshold ∈ {.300, .350, .400, .450, .500, .550, .600, .650, .700, .750, .800, .850} |
| CP-Cluster | 24 | iou_threshold ∈ {.400, .450, .500, .550, .600, .650}; wfa_threshold ∈ {.750, .800, .850, .900} |
| IoU-aware calibration | 24 | threshold ∈ {.000, .025, .050, .075, .100, .125, .150, .175, .200, .225, .250, .275, .300, .325, .350, .375, .400, .425, .450, .475, .500, .525, .550, .575} |
| Seq2Seq-NMS | 24 | threshold ∈ {.000, .025, .050, .075, .100, .125, .150, .175, .200, .225, .250, .275, .300, .325, .350, .375, .400, .425, .450, .475, .500, .525, .550, .575} |
| ASA-NMS | 24 | alpha ∈ {.050, .100, .150, .200}; gamma ∈ {.050, .075, .100, .125, .150, .175} |
| Appearance QUBO | 24 | appearance_weight ∈ {.500, 1.000}; overlap_weight ∈ {.200, .300, .400}; unary_weight ∈ {.300, .400, .500, .600} |
| Local rule L | 24 | threshold ∈ {.300, .325, .350, .375, .400, .425, .450, .475, .500, .525, .550, .575, .600, .625, .650, .675, .700, .725, .750, .775, .800, .825, .850, .875} |
| ASA-NMS* | 24 | alpha ∈ {.050, .100, .150, .200}; gamma ∈ {.050, .075, .100, .125, .150, .175} |
| DPP-MAP* | 24 | ridge ∈ {.000, .001, .010}; scale ∈ {3.162, 10.000, 31.623, 100.000, 316.228, 1000.000, 3162.278, 10000.000} |

From dialdet.decoders.decoder_grid.

## Table B2. Configuration manifest

| Stage | Setting |
|---|---|
| Support | overlap edges at IoU ≥ .25; rescue: top-4 cosine neighbours inside gate ≤ 2.0 |
| Encoder | 128-channel projection, 16-channel class embedding; 2 layers; 4 heads |
| Training | β = .10, γ = .05; learning rate 0.0003, weight decay 0.0001 |
| Objective | (ρ, η, λ, p, θ) = (.08, .20, 1.25, 2, .05) |
| Search | enumerate components with ≤ 12 candidates; width-64 beam; split above 256 |
| Gate | certified iff gap ≤ 1.5% of max(B + ε, 1); fallback threshold 0.5 |
| Budgets | K ∈ {10, 25, 50, 100, 200}; deployed K = 100 |
| Risk | 24 pairs; targets (.05, .10); α = .05; J = 48 |
| Statistics | paired crossed image–seed bootstrap, B = 2,000; slope interval 20,000 replicates |

From configs/ablations/full.json and configs/tables.json.

## Table D1. Certificate record exported for every image

| Field | Type |
|---|---|
| arithmetic | str |
| bound_scope | str |
| budget | int |
| candidate_export_hash | str |
| candidate_ids | list |
| coefficient_cut_pairs | list |
| components | list |
| configuration | dict |
| configuration_hash | str |
| epsilon_twice_grid_units | int |
| gap_grid_units | int |
| image_id | str |
| instance | dict |
| instance_hash | str |
| lower_dp | dict |
| lower_grid | int |
| mass_origin | str |
| requested_budget | int |
| schema | str |
| selected | list |
| split_correction_grid | int |
| split_incumbent | list |
| split_rule | str |
| status | str |
| upper_dp | dict |
| upper_grid | int |

Fields of 000000_d458e3304271_K10.json; 160 records in the focal audit run.
