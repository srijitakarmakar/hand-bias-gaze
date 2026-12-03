# Data and code for every figure and table of the paper

Paper: *Models, but Not Humans, Show a Hand Bias in Gaze Target Estimation*.
One folder per figure and table, with the paper's numbering:

- **Figures** (`fig*`): `figure/` (the paper's PDF and any values table the script writes), `code/` (the drawing script and the scripts that made its input files), `data/` (the files the script reads, at their repository paths), `reproduce.sh`, `README.md`.
- **Tables** (`tab*`): `table.tex` (as in the paper), `data/` (the CSVs the numbers come from), `code/` (the analysis scripts, and `make_table.py`, which rebuilds the table from `data/`), `README.md`.
- `../pipeline/`: the upstream stages (masks, image edits, model inference, GazeFollow-test erasure, retraining).
- `_build/reproduce.py`: the launcher used by every `reproduce.sh`.

## Index

| Item | Folder | Drawn / built by | Main data |
|---|---|---|---|
| Fig. 1 | `main/fig1_teaser` | `make_teaser_final.py` | Gaze-LLE heatmaps (scene 18); `table1_userVLM_point.csv` |
| Fig. 2 | `main/fig2_examples` | `make_main_figs.py examples` | heatmaps of 5 models x 7 conditions (scene 21) |
| Fig. 3 | `main/fig3_benchmark_vs_bias` | `make_main_figs.py corr` | `fig_corr_values.csv`; GazeFollow-test heatmaps |
| Fig. 4 | `main/fig4_gradient_hand` | `make_main_figs.py gradient` | `gradient_hand.csv` (`reanalysis_v6.py`) |
| Fig. 5 | `main/fig5_gradient_objects` | `make_main_figs.py gradient` | `gradient_objects.csv` (`reanalysis_v6.py`) |
| Fig. 6 | `main/fig6_retrain` | `make_main_figs.py retrain_mean` | `area_stats.txt`, `handhead_distance.csv`, splits, `gradient_hand_per_position.csv` |
| Table 1 | `main/tab1_hand_bias` | `reanalysis_v6.py` | `table1_userVLM_{point,heatmap}.csv`, `human_pooled_clicks.csv` |
| Table 2 | `main/tab2_erasure` | `reanalysis_v6.py` | `table1_userVLM_*.csv`, `bgpatch.csv` |
| Fig. S1 | `supp/figS01_pipeline` | `make_supp_figs.py pipeline` | masks, edited images (scene 21) |
| Fig. S2 | `supp/figS02_readout` | `make_supp_figs.py readout` | Chong / GazeAnywhere heatmaps; ViTGaze DARK code |
| Fig. S3 | `supp/figS03_tracking_gazelle` | `make_supp_tracking.py gazelle_baseline` | gradient heatmaps, 6 photographs |
| Fig. S4 | `supp/figS04_objects_gradient` | `make_supp_figs.py objects_gradient` | `objects/gradient_objects.csv` (`analyze_objects_v6.py`) |
| Fig. S5 | `supp/figS05_objects_regression` | `make_supp_figs.py objects_regression` | `objects/regression.csv` |
| Fig. S6 | `supp/figS06_objects_examples` | `make_supp_objects_examples.py scene7image2_no.png 500` | item heatmaps at one placement |
| Fig. S7 | `supp/figS07_within_dataset` | `within_dataset_corr.py` | `model_measures.csv`, `correlations.csv` |
| Figs. S8-S14 | `supp/figS08_tracking_vitgaze` ... `supp/figS14_tracking_page_vitb` | `make_supp_tracking.py <model>` | as Fig. S3 |
| Table S1 | `supp/tabS01_human_judgments` | (inline) | `human_pooled_clicks.csv` |
| Table S2 | `supp/tabS02_gradient_bins` | (inline; recomputed by `make_table.py`) | `supp_gradient_bins.csv`, `positions_v2.csv` |
| Table S3 | `supp/tabS03_models` | (transcribed + computed columns) | `models_transcribed.csv`, `gf_benchmark.csv` |
| Table S4 | `supp/tabS04_gazefollow_reproduction` | `gf_benchmark.py`; `gazeanywhere_gazeco_subset.py` | `gf_benchmark.csv` |
| Table S5 | `supp/tabS05_vlm_rater_agreement` | `kappa.py`, `kappa_repaste.py` | `kappa_by_condition.csv`, rating sheets |
| Table S6 | `supp/tabS06_moving_hand` | `reanalysis_v6.py f3` | `finding3_round2.csv` |
| Table S7 | `supp/tabS07_hand_vs_apples` | `reanalysis_v6.py f4` | `finding4_before_after.csv` |
| Table S8 | `supp/tabS08_regression_apples` | `analyze_variants_v6.py` (paper run: `analyze_variants_v6_without_random_seed2.py`) | `regression.csv` (as in the paper) |
| Table S9 | `supp/tabS09_more_objects` | `analyze_objects_v6.py` | `f4_objects.csv` |
| Table S10 | `supp/tabS10_regression_all_items` | `analyze_objects_v6.py` | `objects/regression.csv` |
| Table S11 | `supp/tabS11_pull_by_angle` | `make_gain_by_angle.py` | `per_position.csv.gz` (`analyze_objects_v6.py`) |
| Table S12 | `supp/tabS12_angle_regression` | `reanalysis_v6.py angreg` | `gradient_angle_regression.csv` |
| Table S13 | `supp/tabS13_annotated_box` | `make_annotated_box_csv.py` | `supp_table1_annotated_box.csv` |
| Table S14 | `supp/tabS14_relative_bias` | `reanalysis_v6.py relbias` | `relative_bias.csv` + Table 1 CSVs |
| Table S15 | `supp/tabS15_gazefollow_erasure` | `analyze_gf_erasure_final.py` | `final/gf_erasure/summary.csv` |
| Table S16 | `supp/tabS16_retrain_summary` | (assembled) | training logs, retrain CSVs, `regression.csv` |
| Table S18 | `supp/tabS18_hand_target_accuracy` | `gf_handtarget_eval.py` | `gf_handtarget/summary.csv` |
| Table S17 | `supp/tabS17_vitgaze_retrain` | `vitgaze_retrain_analysis.py`, `analyze_variants_v6_vitgaze.py` | `vitgaze_gwi.csv`, `variants_vitgaze/regression.csv`, ViTGaze eval logs |

## Re-running

- Figure: `bash <folder>/reproduce.sh` (the `analysis` environment, `environments/conda_analysis.yml`). Output goes to `<folder>/output/`.
- Table: `python <folder>/code/make_table.py`. To regenerate the source CSVs, run the analysis script in `code/` from the repository root, as its README says (this needs the data release unpacked at the repository root).

Conventions:

- Scripts are run from the repository root (shell scripts use `$HANDBIAS_ROOT`, default `.`). External repositories are expected in `third_party/<name>` (see `third_party/README.md`), the GWI photographs and GazeFollow in `data/gwi_originals` and `data/gazefollow`, and conda environments in `$CONDA_ENVS/<name>`.
- Images, heatmap archives (`.npz`) and files over 20 MB are not in this repository; each folder lists the ones it needs in `data/IN_DATA_RELEASE.txt`.
- Human-study participants are identified by pseudonyms (`P001`, ...), consistently across files.
- The no-hand and random-removal training sets are given as lists of removed images, with a script that rebuilds them (`pipeline/5_training_data_intervention/splits/`).
- Numbers are rounded once, half up.
- Table S8 and the last row of Table S16: `analyze_variants_v6.py` draws all its bootstraps from one random stream, so adding a model shifts later intervals slightly. The paper's intervals are reproduced by `code/analyze_variants_v6_without_random_seed2.py` in those folders.
