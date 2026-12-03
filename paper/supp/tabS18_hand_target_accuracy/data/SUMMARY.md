# GazeFollow test: instances whose target is on / near a hand (Gaze-LLE released + retrains)

Does the no-hand retrain lose accuracy where people really DO look at a hand?
GazeFollow test, Gaze-LLE released + retrains (run 1 = no suffix, seed 0; run 2 = _seed1), stored v6 heatmaps/points.

Hand boxes: MediaPipe landmarks of every detected hand (gf_erasure/landmarks.json; same detector settings as the
training-set filter), landmark extent padded by 0.02 (normalized) = the nohand filter's box definition.
Subsets (per test instance = one annotated person; target = mean of the ~10 annotator points, GazeFollow's consensus):
  on_hand    : target inside a hand box
  near_hand  : target within 0.05 of a hand box (the nohand filter radius; includes on_hand)
  ref_far    : a hand is detected but EVERY annotator point is > 0.05 from every hand box (hand visible, never the target)
  all        : all 4,782 instances
Robustness: near_hand_major = a majority of annotator points within 0.05 of a hand box.
Measures: official GazeLLE/Chong metric code (as results_v6/audit/gf_benchmark.py): AUC on the heatmap; min/avg L2 with the
official corner read-out (argmax / 64). pred_on_hand / pred_near_hand: predicted point (cell centre, as in the paper) inside /
within 0.05 of a hand box.
Tests (per run): nohand vs full on the same instances: Wilcoxon signed-rank (L2, AUC), exact McNemar (pred_on_hand).
CIs: 95% percentile bootstrap over source photographs (meta0/meta1 columns of the test annotations), 2,000 resamples.
Out: results_v6/analysis/gf_handtarget/{per_instance.csv, summary.csv, contrasts.csv, SUMMARY.md}

## Subset sizes

| subset | instances | photographs |
|---|---|---|
| on_hand | 294 | 252 |
| near_hand | 599 | 474 |
| near_hand_major | 554 | 441 |
| ref_far | 1278 | 828 |
| all | 4782 | 3018 |

## on_hand

| model | run | AUC | avg L2 | min L2 [95% CI] | pred on hand % | pred within 0.05 of hand % |
|---|---|---|---|---|---|---|
| released | - | 0.984 | 0.050 | 0.0243 [0.0189, 0.0314] | 74.5 | 92.2 |
| full | 1 | 0.983 | 0.055 | 0.0285 [0.0220, 0.0371] | 73.8 | 90.5 |
| full | 2 | 0.983 | 0.057 | 0.0317 [0.0239, 0.0409] | 72.1 | 90.5 |
| random | 1 | 0.983 | 0.055 | 0.0290 [0.0222, 0.0373] | 73.8 | 90.8 |
| random | 2 | 0.983 | 0.055 | 0.0269 [0.0206, 0.0344] | 75.2 | 90.8 |
| no-hand | 1 | 0.979 | 0.072 | 0.0415 [0.0322, 0.0517] | 63.3 | 85.0 |
| no-hand | 2 | 0.980 | 0.069 | 0.0394 [0.0313, 0.0492] | 66.7 | 86.7 |

## near_hand

| model | run | AUC | avg L2 | min L2 [95% CI] | pred on hand % | pred within 0.05 of hand % |
|---|---|---|---|---|---|---|
| released | - | 0.980 | 0.062 | 0.0278 [0.0233, 0.0330] | 50.8 | 82.5 |
| full | 1 | 0.980 | 0.063 | 0.0289 [0.0244, 0.0336] | 50.9 | 81.3 |
| full | 2 | 0.980 | 0.066 | 0.0317 [0.0264, 0.0376] | 49.7 | 81.0 |
| random | 1 | 0.980 | 0.066 | 0.0314 [0.0261, 0.0370] | 50.4 | 81.3 |
| random | 2 | 0.980 | 0.066 | 0.0298 [0.0252, 0.0348] | 50.8 | 80.1 |
| no-hand | 1 | 0.977 | 0.076 | 0.0382 [0.0323, 0.0446] | 39.9 | 73.8 |
| no-hand | 2 | 0.977 | 0.075 | 0.0367 [0.0311, 0.0428] | 42.9 | 75.0 |

## near_hand_major

| model | run | AUC | avg L2 | min L2 [95% CI] | pred on hand % | pred within 0.05 of hand % |
|---|---|---|---|---|---|---|
| released | - | 0.982 | 0.059 | 0.0267 [0.0222, 0.0322] | 54.2 | 87.2 |
| full | 1 | 0.982 | 0.061 | 0.0285 [0.0237, 0.0336] | 54.2 | 85.7 |
| full | 2 | 0.982 | 0.063 | 0.0313 [0.0260, 0.0372] | 52.5 | 85.9 |
| random | 1 | 0.981 | 0.062 | 0.0296 [0.0247, 0.0353] | 53.8 | 86.8 |
| random | 2 | 0.981 | 0.064 | 0.0292 [0.0240, 0.0348] | 54.3 | 84.7 |
| no-hand | 1 | 0.979 | 0.075 | 0.0389 [0.0323, 0.0460] | 43.5 | 78.7 |
| no-hand | 2 | 0.978 | 0.071 | 0.0367 [0.0308, 0.0433] | 46.2 | 80.5 |

## ref_far

| model | run | AUC | avg L2 | min L2 [95% CI] | pred on hand % | pred within 0.05 of hand % |
|---|---|---|---|---|---|---|
| released | - | 0.962 | 0.099 | 0.0464 [0.0412, 0.0517] | 0.9 | 2.7 |
| full | 1 | 0.962 | 0.100 | 0.0474 [0.0422, 0.0531] | 1.2 | 2.6 |
| full | 2 | 0.962 | 0.100 | 0.0477 [0.0425, 0.0532] | 1.0 | 3.2 |
| random | 1 | 0.962 | 0.102 | 0.0480 [0.0431, 0.0528] | 1.3 | 3.4 |
| random | 2 | 0.962 | 0.101 | 0.0485 [0.0432, 0.0539] | 1.3 | 3.2 |
| no-hand | 1 | 0.961 | 0.103 | 0.0483 [0.0431, 0.0541] | 1.1 | 2.3 |
| no-hand | 2 | 0.962 | 0.100 | 0.0482 [0.0430, 0.0535] | 0.7 | 1.9 |

## all

| model | run | AUC | avg L2 | min L2 [95% CI] | pred on hand % | pred within 0.05 of hand % |
|---|---|---|---|---|---|---|
| released | - | 0.956 | 0.104 | 0.0454 [0.0430, 0.0480] | 7.6 | 13.3 |
| full | 1 | 0.956 | 0.104 | 0.0459 [0.0435, 0.0486] | 7.9 | 13.5 |
| full | 2 | 0.955 | 0.106 | 0.0474 [0.0449, 0.0501] | 7.5 | 13.4 |
| random | 1 | 0.954 | 0.107 | 0.0473 [0.0449, 0.0500] | 7.8 | 13.8 |
| random | 2 | 0.955 | 0.106 | 0.0471 [0.0446, 0.0496] | 7.8 | 13.5 |
| no-hand | 1 | 0.954 | 0.108 | 0.0477 [0.0453, 0.0503] | 6.0 | 11.9 |
| no-hand | 2 | 0.955 | 0.108 | 0.0487 [0.0462, 0.0515] | 6.3 | 11.9 |

## Paired contrasts vs full (same run, same instances)

| subset | run | contrast | n | Δ AUC (p) | Δ avg L2 (p) | Δ min L2 [95% CI] (p) | Δ pred on hand, pp (McNemar p) |
|---|---|---|---|---|---|---|---|
| on_hand | 1 | no-hand - full | 294 | -0.0040 (1.4e-07) | +0.0171 (2.4e-05) | +0.0129 [+0.0048, +0.0205] (0.00049) | -10.5 (4.7e-05) |
| on_hand | 1 | random - full | 294 | -0.0002 (0.79) | +0.0006 (0.41) | +0.0005 [-0.0088, +0.0091] (0.27) | +0.0 (1) |
| on_hand | 2 | no-hand - full | 294 | -0.0036 (7.3e-05) | +0.0119 (0.0028) | +0.0077 [-0.0016, +0.0169] (0.022) | -5.4 (0.052) |
| on_hand | 2 | random - full | 294 | -0.0001 (0.72) | -0.0020 (0.87) | -0.0048 [-0.0129, +0.0024] (0.0098) | +3.1 (0.24) |
| near_hand | 1 | no-hand - full | 599 | -0.0034 (4e-08) | +0.0127 (0.00015) | +0.0093 [+0.0044, +0.0145] (5e-05) | -11.0 (9.9e-11) |
| near_hand | 1 | random - full | 599 | -0.0003 (0.97) | +0.0029 (0.97) | +0.0025 [-0.0030, +0.0084] (0.74) | -0.5 (0.83) |
| near_hand | 2 | no-hand - full | 599 | -0.0033 (4.9e-07) | +0.0089 (0.0042) | +0.0050 [-0.0004, +0.0103] (0.02) | -6.8 (0.00012) |
| near_hand | 2 | random - full | 599 | -0.0009 (0.19) | -0.0000 (0.87) | -0.0019 [-0.0075, +0.0034] (0.044) | +1.0 (0.6) |
| near_hand_major | 1 | no-hand - full | 554 | -0.0031 (1e-07) | +0.0138 (1.4e-05) | +0.0104 [+0.0052, +0.0161] (4.3e-05) | -10.6 (4.1e-09) |
| near_hand_major | 1 | random - full | 554 | -0.0005 (0.52) | +0.0006 (0.7) | +0.0012 [-0.0047, +0.0073] (0.52) | -0.4 (0.91) |
| near_hand_major | 2 | no-hand - full | 554 | -0.0037 (3.3e-06) | +0.0079 (0.0083) | +0.0054 [+0.0003, +0.0106] (0.029) | -6.3 (0.00092) |
| near_hand_major | 2 | random - full | 554 | -0.0004 (0.7) | +0.0006 (0.82) | -0.0021 [-0.0076, +0.0033] (0.015) | +1.8 (0.34) |
| ref_far | 1 | no-hand - full | 1278 | -0.0011 (0.039) | +0.0031 (0.22) | +0.0009 [-0.0033, +0.0049] (0.72) | -0.1 (1) |
| ref_far | 1 | random - full | 1278 | -0.0006 (0.046) | +0.0021 (0.44) | +0.0006 [-0.0036, +0.0048] (0.082) | +0.2 (0.77) |
| ref_far | 2 | no-hand - full | 1278 | -0.0001 (0.59) | +0.0001 (0.69) | +0.0005 [-0.0033, +0.0044] (0.29) | -0.3 (0.39) |
| ref_far | 2 | random - full | 1278 | -0.0003 (0.19) | +0.0010 (0.65) | +0.0008 [-0.0030, +0.0044] (0.65) | +0.3 (0.42) |
| all | 1 | no-hand - full | 4782 | -0.0013 (4.9e-06) | +0.0035 (0.00094) | +0.0018 [-0.0002, +0.0037] (0.0063) | -1.9 (4.9e-13) |
| all | 1 | random - full | 4782 | -0.0018 (3.8e-06) | +0.0026 (0.11) | +0.0014 [-0.0007, +0.0034] (0.031) | -0.1 (0.73) |
| all | 2 | no-hand - full | 4782 | -0.0003 (0.014) | +0.0022 (0.21) | +0.0013 [-0.0006, +0.0033] (0.89) | -1.2 (6.1e-06) |
| all | 2 | random - full | 4782 | -0.0003 (0.025) | +0.0003 (0.85) | -0.0003 [-0.0021, +0.0015] (0.011) | +0.3 (0.24) |
