# Pipeline: what the figure and table folders build on

Each figure/table folder holds the script that draws it and the files it reads. Those files were made by the stages below.
The scripts here are the ones we ran; only machine-specific paths were rewritten (see `paper/README.md`). Run them from the repository root.
Order of the analysis scripts that turn model outputs into the CSVs: `reanalysis_v6.py` (Tables 1-2, S6, S7, S12, S14; gradients),
`analyze_variants_v6.py` (Table S8), `analyze_objects_v6.py` (Tables S9-S11, Figs. S4-S5), `analyze_gf_erasure_final.py` (Table S15),
`gf_handtarget_eval.py` (Table S18), `within_dataset_corr.py` (Fig. S7), `results_v6/audit/gf_benchmark.py` (Table S4). They are copied into the folders that use them.

Environments (`environments/`): Gaze-LLE and Chong use `conda_gazelle.yml`, PAGE `pip_page.txt`, Sharingan `pip_sharingan.txt`, ViTGaze training `pip_vitgaze_train.txt`,
GazeAnywhere and the VLMs `conda_qwen.yml`; LaMa scripts `conda_inpaint.yml`; MediaPipe scripts `conda_handdetect.yml`; analysis and figure scripts `conda_analysis.yml`.

## 1_masks_and_annotations: Hand / object / person masks for the 52 GWI photographs and the shift picker

- `1_masks_and_annotations/build_masks_v2.py` (from `hand_masks_v2_candidates/build_masks_v2.py`): MediaPipe hand landmarks -> candidate hand masks (`candidates.json`, `masks_v2/`)
- `1_masks_and_annotations/build_tight_masks.py` (from `hand_masks_v2_candidates/build_tight_masks.py`): tight hand outline (`tight_hand/`) and hand + held object (`tight_unit/`), checked by hand
- `1_masks_and_annotations/build_object_masks.py` (from `hand_masks_v2_candidates/build_object_masks.py`): SAM masks of the held objects
- `1_masks_and_annotations/fix_object_masks.py` (from `hand_masks_v2_candidates/fix_object_masks.py`): manual corrections of the object masks
- `1_masks_and_annotations/build_person_masks.py` (from `hand_masks_v2_candidates/build_person_masks.py`): person masks (background-patch placement rule)
- `1_masks_and_annotations/build_shift_picker.py` (from `hand_masks_v2_candidates/build_shift_picker.py`): builds the browser picker used to choose the hand-placed shifts (selections frozen in `shift_picker/shift_selections*_FINAL_*.json`)
- `1_masks_and_annotations/recompute_target_overlap_v2.py` (from `recompute_target_overlap_v2.py`): on_target flags recomputed with the corrected targets `annotations/Bounding_boxes_out_v2.csv` (scenes 1 and 6 fixed)

## 2_image_manipulations: Edited GWI images (5,632 distinct for the main paper)

- `2_image_manipulations/make_erasure_v3.py` (from `make_erasure_v3.py`): `gwi_erasure_v3/{original,repaste,erased}`: LaMa erasure of the hand outline dilated 7 px, and the re-pasted control
- `2_image_manipulations/make_bgpatch_ctrl.py` (from `make_bgpatch_ctrl.py`): `gwi_bgpatch/`: the same patch inpainted at 3 random background locations per photograph
- `2_image_manipulations/make_shift_v4.py` (from `make_shift_v4.py`): `gwi_shift_v4/` (round 1) and `gwi_shift_r2/` (round 2): hand-placed shifts; `shifts.csv` holds the detected hand box (cond == original) used everywhere
- `2_image_manipulations/make_gradient_h.py` (from `make_gradient_h.py`): `gwi_gradient_h/`: horizontal gradient, 50-px steps; `positions_v2.csv`
- `2_image_manipulations/make_apple_ctrl.py` (from `make_apple_ctrl.py`): `gwi_apple_ctrl/`: apple of the hand's area at every placement
- `2_image_manipulations/make_apple_variants.py` (from `make_apple_variants.py`): `gwi_apple_{matched,gray,scrambled}/`
- `2_image_manipulations/make_object_ctrl.py` (from `make_object_ctrl.py`): `gwi_{mug,phone,plant}_{ctrl,matched,gray,scrambled}/`, `gwi_noise_square/`
- `2_image_manipulations/measure_salience.py` (from `measure_salience.py`): spectral-residual saliency and colour contrast per item and placement (`results_v5/salience/`)
- `2_image_manipulations/measure_salience_objects.py` (from `measure_salience_objects.py`): same for the mug / phone / plant / noise sets (`results_v6/salience_objects/`)

## 3_model_inference: Model outputs (points + heatmaps) for every image set

- `3_model_inference/run_models_v5.py` (from `run_models_v5.py`): Gaze-LLE (released + retrains) and PAGE -> `results_v5/<set>/{points,heatmaps}_<tag>`
- `3_model_inference/run_models_v6.py` (from `run_models_v6.py`): official-preprocessing runner: Chong, ViTGaze (518 + DARK), Sharingan, GazeAnywhere, Gaze-LLE seed-2 retrains, GazeFollow test -> `results_v6/<set>/`
- `3_model_inference/gazeanywhere_native_centre.py` (from `gazeanywhere_native_centre.py`): GazeAnywhere native 64x64 heatmaps + cell-centre points (`points_gazeanywhere_centre.csv`)
- `3_model_inference/gazeanywhere_utils.py` (from `gazeanywhere_utils.py`): model loader
- `3_model_inference/vitgaze_utils.py` (from `vitgaze_utils.py`): model loader (uses `vitgaze_shim/`)
- `3_model_inference/sharingan_utils.py` (from `sharingan_utils.py`): model loader
- `3_model_inference/caption_qwen_appearance.py` (from `caption_qwen_appearance.py`): Qwen3-VL appearance descriptions used as GazeAnywhere prompts (`qwen_appearance_*.json`)
- `3_model_inference/build_official_gazeco_prompts.py` (from `build_official_gazeco_prompts.py`): official Gaze-Co prompts for GazeFollow test (`gazeco_gazefollow_test.json`)
- `3_model_inference/run_vlm_erasure.py` (from `run_vlm_erasure.py`): Qwen3-VL / InternVL3 answers on the erasure set (`results_v5/vlm_erasure/`)
- `3_model_inference/run_v6_all.sh` (from `results_v6/run_v6_all.sh`): run chain for results_v6
- `3_model_inference/run_v6_objects.sh` (from `results_v6/run_v6_objects.sh`): run chain, object sets
- `3_model_inference/run_v6_seed2.sh` (from `results_v6/run_v6_seed2.sh`): run chain, seed-2 retrains
- `3_model_inference/run_v6_random_seed2_after_training.sh` (from `results_v6/run_v6_random_seed2_after_training.sh`): run chain, random-removal seed 2
- `3_model_inference/run_gazeanywhere_native.sh` (from `results_v6/run_gazeanywhere_native.sh`): run chain, GazeAnywhere native maps

## 4_gazefollow_test_erasure: Counterfactual erasure on GazeFollow test images (Table S15)

- `4_gazefollow_test_erasure/gf_erasure_select.py` (from `gf_erasure_select.py`): MediaPipe on the test images, selection rule (no annotator near a hand)
- `4_gazefollow_test_erasure/gf_erasure_masks.py` (from `gf_erasure_masks.py`): SAM hand masks
- `4_gazefollow_test_erasure/gf_erasure_inpaint.py` (from `gf_erasure_inpaint.py`): LaMa erasure + re-pasted control

## 5_training_data_intervention: Gaze-LLE and ViTGaze retrains (Fig. 6, Tables S16-S18)

Step-by-step retraining guide: [`5_training_data_intervention/README.md`](5_training_data_intervention/README.md).

- `5_training_data_intervention/splits/`: the images removed for the no-hand and random-removal training sets, and `make_splits.py`, which rebuilds both sets from the full training files (identical to the ones we trained on)
- `5_training_data_intervention/train_gazefollow_seed.py`: `train_gazefollow.py` with a `--seed` argument (seeds 0 and 1 = runs 1 and 2)
- `5_training_data_intervention/vitgaze/`: ViTGaze training configs and launch scripts (seeds 0 and 2 = runs 1 and 2; also in `paper/supp/tabS17_vitgaze_retrain/code/training/`)

- `5_training_data_intervention/detect_train_hand_boxes.py` (from `results_v5/train_hand_boxes/detect_train_hand_boxes.py`): MediaPipe hand boxes on the training images (`train_hand_boxes.csv`, `area_stats.txt`: 41.6% / 19.5% / 2.49%)
- `5_training_data_intervention/handhead_distance.py` (from `handhead_distance.py`): head, hand and target distances per training image (`handhead_distance.csv`, Fig. 6b)
- `5_training_data_intervention/train_gazefollow.py` (from `gazelle_repo/scripts/train_gazefollow.py`): stock Gaze-LLE training script (only data path and seed changed); logs `log_<set>[_seed1].txt` in the repository root
- `5_training_data_intervention/finetune_check.ipynb` (from `gazelle_repo/data_prep/finetune_check.ipynb`): builds the training lists `splits/{full,nohand,randomctrl}/` (with `third_party/GazeAnywhere/data/gazelle_finetuning_check.ipynb`)
