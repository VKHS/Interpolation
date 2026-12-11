# DIAL-Det tables

> SYNTHETIC rehearsal: every run comes from synthetic candidates. Not a measured result.

## Table 1. DIAL-Det S against the tuned local rule L on the same evidence

| Dataset | Detector | r_N % | Native | L | S | Δ100 ± w | Holm | Δ10 | Holm |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| COCO | YOLOv8n | 10.6 | 76.13 | 74.33 | 74.65 | .32 ± 1.90 |  | .17 |  |
| COCO | YOLOv12-L | 7.1 | 78.14 | 74.94 | 72.39 | −2.56 ± 3.30 |  | −.25 |  |
| COCO | YOLO26s O2M | 10.1 | 73.87 | 70.41 | 68.12 | −2.29 ± 1.92 |  | −1.26 |  |
| COCO | Faster R-CNN | 12.3 | 74.31 | 75.69 | 73.81 | −1.88 ± 2.55 |  | −.47 |  |
| COCO | Faster R-CNN, HP | 30.8 | 62.48 | 70.29 | 68.06 | −2.23 ± 4.14 |  | 3.68 |  |
| COCO | D-FINE-L° | .0 | 77.00 | 70.48 | 70.08 | −.40 ± 1.14 |  | −.11 |  |
| COCO | DEIM-L° | .0 | 79.09 | 73.22 | 71.98 | −1.25 ± 1.89 |  | −.60 |  |
| COCO | DEIMv2-S° | .0 | 79.76 | 72.15 | 71.77 | −.38 ± 2.64 |  | −.30 |  |
| COCO | DINO-R50° | .0 | 76.02 | 72.70 | 69.42 | −3.28 ± 2.97 |  | 4.60 |  |
| COCO | YOLO26s O2O° | .0 | 79.00 | 71.77 | 69.02 | −2.75 ± 4.73 |  | .67 |  |
| CrowdHuman | R50-FPN (focal) | 25.8 | 70.82 | 92.84 | 89.21 | −3.63 ± 2.44 |  | −1.66 |  |
| CrowdHuman | R50-FPN, 8k | 25.7 | 70.54 | 92.00 | 88.21 | −3.79 ± 2.25 | ✓ | −.32 |  |
| CrowdHuman | DINO-R50° | .0 | 85.67 | 86.79 | 85.44 | −1.35 ± 3.85 |  | −.85 |  |
| CrowdHuman | CrowdDet | 20.0 | 76.57 | 86.97 | 87.49 | .52 ± 2.79 |  | .79 |  |
| CrowdHuman | DDQ-DETR° | .0 | 86.92 | 86.59 | 87.44 | .86 ± 3.46 |  | 5.24 |  |
| CityPersons | R50-FPN | 27.3 | 31.29 | 28.85 | 47.37 | −18.52 ± 12.11 | ✓ | −15.21 |  |

Metrics: AP (COCO), AP50 (CrowdHuman), MR−2 (CityPersons, Δ = L − S). ° one-to-one detector. Pooled one-to-one COCO Δ100: −1.61 ± 1.31.

## Table 2. Decoders on frozen candidates

| Evidence | Decoder | AP50 frozen | AP50 own | MR−2 | JI | ms | COCO v8n | COCO FR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| native | Greedy NMS, tuned | 91.91 | – | 35.34 | 81.23 | .12 | 73.55 | 73.70 |
| native | Soft-NMS | 88.63 | 86.69 | 47.06 | 69.90 | .22 | 74.46 | 73.76 |
| native | DIoU-NMS | 91.75 | – | 36.01 | 79.38 | .19 | 73.55 | 73.93 |
| native | CP-Cluster | 88.62 | 91.18 | 45.56 | 66.76 | .19 | 78.07 | 77.43 |
| own | IoU-calibration | 87.67 | 92.55 | 46.49 | 75.58 | .17 | 75.42 | 73.20 |
| own | Seq2Seq-NMS | 88.25 | – | 46.44 | 68.62 | .72 | – | – |
| own | ASA-NMS | 91.50 | – | 36.91 | 80.33 | .09 | 78.11 | 76.92 |
| own | Appearance QUBO | 93.40 | – | 6.95 | 93.94 | .45 | 75.92 | 76.36 |
| ours | Local rule L | 92.84 | – | 18.72 | 89.11 | 4.60 | 74.33 | 75.69 |
| ours | ASA-NMS* | 89.75 | – | 15.84 | 89.77 | 4.61 | 74.22 | 72.98 |
| ours | DPP-MAP* | 89.02 | – | 37.96 | 75.13 | 4.84 | 73.03 | 74.31 |
| ours | DIAL-Det S | 89.21 | 74.74 | 43.82 | 79.21 | 69.90 | 74.65 | 73.81 |

CrowdHuman focal audit, K = 100, 5 seeds; External family: 0 of 11 DIAL-Det contrasts survive Holm.

## Table F1. Risk audit, complete policy

| Risk | n | mean | s² | U | target | audit |
|---|---|---:|---:|---:|---:|---:|
| Waste, all | 800 | .016 | .0003 | .041 | .05 | .040 |
| Shortfall, all | 800 | .009 | .0015 | .036 | .10 | .011 |
| Shortfall, HP | 160 | .010 | .0010 | .131 | – | .022 |

Selected (ρ, λ) = (.12, 2.0); feasible configurations: 6.

## Table F2. Certificate statistics on the audit split

| Quantity | Population | Value |
|---|---|---:|
| Rounded optimum | audit images | 78.1% |
| Certified within the gate | audit images | .0% |
| Uncertified, S returned | audit images | 21.88% |
| Fallback to L | audit images | .00% |
| Gate ratio p50 / p90 / p99 | images not rounded optima | 14.63 / 30.32 / 34.7% |
| Optimum established offline (integer bounds or MILP) | all audit images | 100.0% |
| Optimum proven by integer bounds | all audit images | 78.1% |
| Optimum from the offline MILP, within its tolerance | all audit images | 21.9% |
| Incumbent without proof of optimality | all audit images | .00% |
| Returned set optimal | images with an established optimum | 100.0% |
| Certified gap vs. true gap, median | certified images | – vs. –% |
| Returned set optimal | uncertified images | 100% |
| Miss bound (C.6) non-vacuous | audit images with Q > 0 | 65.6% |
| Miss bound vs. realized misses, mean | audit images | 4.4 vs. .09 |

## Table F3. Workload and latency, focal setting, audit split

| Quantity | Value |
|---|---|
| Candidates N: mean / p99 | 18 / 37 |
| Support edges, overlap / rescue: mean | 61 / 17 |
| Retained edges per candidate | 1.8 |
| Components per image: mean | 8 |
| Component size, candidate-weighted median | 3 |
| Largest component: median / p99 | 5 / 24 |
| Enumerated: components / candidates | 97.1 / 77% |
| Images with a component split | .0% |
| LPs per image: median / p99 | 0 / 24 |
| Support / encoder / transfer (ms, mean) | .90 / 3.81 / .08 |
| Allocation / checking (ms, mean) | 56.01 / 32.43 |
| Total (ms): mean / p99 / max | 93.24 / 451.84 / 463.3 |
| Share above the 8 ms soft target | 53.1% |

32 timed images.

## Table F4. Identity-evidence diagnostics (%, log-mass error in nats)

| Model | pair recall | fragment. | bridging | merges | splits | |e_u| p50 / p90 | mass-robust |
|---|---|---:|---:|---:|---:|---:|---:|
| Full model | 100.0 | 3.9 | 32.3 | 12.1 | 18.5 | .21 / .55 | 92.8 |
| -R, no rescue branch | 100.0 | .7 | 34.1 | 15.8 | 2.1 | .08 / .60 | 91.6 |
| -T, gamma = 0 | 100.0 | 2.0 | 31.9 | 13.1 | 16.4 | .20 / .57 | 94.0 |
| -M, beta = 0 | 100.0 | 5.2 | 32.6 | 11.4 | 20.1 | .20 / .57 | 94.7 |

## Table F5. Budget sweep with evidence fixed

| K | H > K % | |S| = K % | admissions % | replacements % | replacement share % | refill % | ΔAP50 CrowdHuman | ΔAP COCO-HP |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 10 | 15.6 | 53.1 | .51 | 4.57 | 90 | 86 | −1.66 | 3.68 |
| 25 | .0 | .0 | .96 | .00 | 0 | 82 | −3.63 | −1.28 |
| 50 | .0 | .0 | .96 | .00 | 0 | 82 | −3.63 | −2.23 |
| 100 | .0 | .0 | .96 | .00 | 0 | 82 | −3.63 | −2.23 |
| 200 | .0 | .0 | .96 | .00 | 0 | 82 | −3.63 | −2.23 |

Admissions and replacements as % of ΣQ; pooled over the five seeds.

## Table F6. Focal CrowdHuman R50-FPN by encoder seed (AP50)

| Seed | L | S | Δ100 | Δ10 |
|---|---|---:|---:|---:|
| 1 | 92.87 | 86.86 | −6.01 | −3.14 |
| 2 | 93.19 | 90.36 | −2.83 | −.28 |
| 3 | 93.58 | 89.47 | −4.11 | −.87 |
| 4 | 90.63 | 89.14 | −1.49 | −.33 |
| 5 | 93.92 | 90.20 | −3.72 | −3.71 |
| mean | 92.84 | 89.21 | −3.63 | −1.66 |
| SD | 1.30 | 1.40 | 1.66 | 1.64 |

L is tuned per seed on development.

## Mechanism cells (focal AP50, K = 100, five-seed mean)

| Cell | AP50 |
|---|---|
| F_S_on | 89.21 |
| F_G_on | 88.94 |
| Q_S_on | 91.40 |
| Q_G_on | 91.21 |
| F_S_off | 89.40 |
| F_G_off | 88.30 |
| Q_S_off | 91.84 |
| Q_G_off | 91.18 |
| R | 88.33 |
| T | 88.91 |
| A | 89.05 |
| N | 89.31 |
| P | 89.09 |

F/Q objective, S/G search, on/off mass loss.

## Mechanism family (Table E3), paired crossed bootstrap

| Contrast | ΔAP50 | w | Holm |
|---|---|---:|---:|
| full objective F over quadratic Q | −2.19 | 1.99 |  |
| Algorithm 1 search over greedy | .26 | 1.00 |  |
| mass loss, under F | −.20 | 1.39 |  |
| mass loss, under Q | −.44 | 1.96 | – |
| interaction | .25 | 1.51 |  |
| -R, no rescue branch | .88 | 2.85 |  |
| -T, gamma = 0 | .30 | 1.22 |  |
| -N, mu = 1, eta retuned | −.10 | .94 |  |
| -P, rho = 0 | .12 | 1.17 |  |
| -A, no appearance | .15 | 2.71 |  |
| -M, beta = 0 | −.20 | 1.34 | – |

– marks a reported contrast outside the family.

## Oracle sequence: allocation shortfall Q − C

| Evidence | Q − C | (Q − C)/Q % |
|---|---|---:|
| learned evidence | 3 | 1.44 |
| oracle quality | 1 | .48 |
| identity oracle in support | 3 | 1.44 |
| identity oracle | 3 | 1.44 |
| both oracles | 1 | .48 |
| both + exact search | 1 | .48 |

Geometry and scores fixed; deployed encoder.

## Corruption test: Q − C (pooled shortfall %), kind@share

| Corruption | deployed | gamma_zero |
|---|---|---:|
| bridging@0 | 3 (1.44%) | 2 (.96%) |
| bridging@0.05 | 3 (1.44%) | 2 (.96%) |
| bridging@0.1 | 3 (1.44%) | 2 (.96%) |
| bridging@0.2 | 4 (1.91%) | 3 (1.44%) |
| bridging@0.3 | 6 (2.87%) | 5 (2.39%) |
| fragmentation@0 | 3 (1.44%) | 2 (.96%) |
| fragmentation@0.05 | 3 (1.44%) | 2 (.96%) |
| fragmentation@0.1 | 3 (1.44%) | 2 (.96%) |
| fragmentation@0.2 | 3 (1.44%) | 2 (.96%) |
| fragmentation@0.3 | 3 (1.44%) | 2 (.96%) |

## Clone test: ΔAP50 against one copy

| Variant | b = 1 | b = 2 | b = 4 | b = 8 |
|---|---|---:|---:|---:|
| unnormalized coverage | +.00 | −.62 | −3.66 | −6.04 |
| no mass loss | +.00 | −1.84 | −4.35 | −5.75 |
| DIAL-Det | +.00 | −.30 | −3.24 | −3.61 |

## Dense-group test: share of the b persons matched, %

| Method | b = 2 | b = 3 | b = 4 | b = 5 | b = 6 | b = 7 | b = 8 |
|---|---|---:|---:|---:|---:|---:|---:|
| DIAL-Det S | 98.3 | 100.0 | 100.0 | 98.0 | 100.0 | 100.0 | 98.8 |
| Greedy NMS, tuned | 91.7 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| Soft-NMS | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| DIoU-NMS | 91.7 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| CP-Cluster | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| IoU-calibration | 83.3 | 88.9 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| Seq2Seq-NMS | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| ASA-NMS | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| Appearance QUBO | 100.0 | 100.0 | 100.0 | 90.0 | 91.7 | 92.9 | 87.5 |
| Local rule L | 90.0 | 80.0 | 97.5 | 92.0 | 98.3 | 100.0 | 97.5 |
| ASA-NMS* | 90.0 | 71.1 | 90.0 | 78.0 | 98.3 | 91.4 | 77.5 |
| DPP-MAP* | 98.3 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| groups | 6 | 3 | 2 | 2 | 2 | 2 | 2 |

## Heterogeneity: recovered rate r_L − r_S on r_N

| Quantity | Value | Interval |
|---|---|---:|
| slope through the origin | .051 | [−.069, .181] |
| Pearson r | .29 |  |
| without coco_faster_rcnn_hp | .092 | r = .44 |
| crowdhuman_r50_fpn_focal predicted / observed | 1.41 / .86 | [−6.29, 9.10] |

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
