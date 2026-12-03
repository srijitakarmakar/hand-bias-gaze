<h1 align="center">Models, but Not Humans, Show a Hand Bias in Gaze Target Estimation</h1>


<p align="center">
<b>Paper</b> (arXiv link coming soon) &nbsp;|&nbsp; <b>GWI</b>: held out, <a href="data/README.md">evaluation on request</a> &nbsp;|&nbsp; <a href="tools/handbias_check"><b>Test your model</b></a> &nbsp;|&nbsp; <a href="#citation"><b>Citation</b></a>
</p>

<p align="center"><img src="docs/assets/teaser.png" alt="Gaze-LLE predicts the person's hand; humans do not" width="100%"></p>

Gaze target estimation models often predict the gazer's **hand** rather than the true gaze target. Human observers do not.

- **GWI (Gaze Winograd Images):** 52 photographs of real scenes in which the hand and the gaze target are separated by construction, judged by 225 human observers (5,850 judgments).
- **Ten models**, dedicated gaze target estimation models and general vision-language models, place their prediction on the hand in up to 63% of photographs; humans in 0.7%.
- **Over 5,600 controlled manipulations** (erasing, moving and replacing the hand; 19,464 including the additional object substitutions in the supplement) show that the hand itself attracts the predictions.
- **Retraining** without the GazeFollow images whose target is on or near a hand reduces the bias (Gaze-LLE 63% → 38%, ViTGaze 40% → 19%); removing the same number of random images does not.
- Accuracy on the GazeFollow benchmark is not significantly correlated with the bias.

## Results: hand bias on the original photographs (Table 1)

Percentage of the 52 GWI photographs in which the prediction falls in the hand box (the hand is never the gaze target), for photographs with an object in the hand (held) and without (empty), and the share of the heatmap inside the hand box.

| Model | All | Held | Empty | Heatmap share |
|---|---:|---:|---:|---:|
| Gaze-LLE | 63 | 73 | 54 | 37 |
| ViTGaze | 40 | 54 | 27 | 22 |
| GazeAnywhere | 27 | 35 | 19 | 12 |
| Chong et al. | 25 | 27 | 23 | 13 |
| Sharingan | 23 | 27 | 19 | 16 |
| PAGE ViT-S | 15 | 23 | 8 | 11 |
| PAGE ViT-H+ | 15 | 27 | 4 | 11 |
| PAGE ViT-B | 6 | 12 | 0 | 5 |
| Qwen3-VL (free text) | 42 | 62 | 23 | – |
| InternVL3 (free text) | 48 | 69 | 27 | – |
| **Humans (n = 225)** | **0.7** | **1.2** | **0.2** | – |
| Chance | 5.9 | | | 5.9 |

## Measures

| Measure | Definition |
|---|---|
| **Point on hand** | Share of photographs in which the predicted gaze point falls inside the hand box. For every model, the point is the center of the highest-valued heatmap cell. VLMs: the free-text answer names the hand or the held object. Primary measure. |
| **Heatmap share** | Share of the heatmap inside the hand box, after subtracting its minimum and normalizing it to sum to one. A uniform heatmap scores the box's share of the image (5.9% on average). |
| **Erasure effect** | Point and heatmap measures on the re-pasted control vs. the image with the hand erased, in the same box (Table 2). |
| **Pull** | Heatmap share on the hand box after the hand is moved, minus the share in the same box in the unmoved photograph (Fig. 4). |
| **Hand-specific pull** | Extra pull of the hand over an equally salient scrambled apple at the same placements, controlling for saliency and color contrast (regression, Table S8). |

Paired comparisons use the exact McNemar test (point) and the Wilcoxon signed-rank test (heatmap), with Benjamini–Hochberg correction across models. Confidence intervals are 95% bootstrap intervals over the 26 scenes.

## Test your model for hand bias

`tools/handbias_check/` runs the paper's counterfactual erasure test on any images with annotated people. It detects the hands
with MediaPipe, erases them with SAM and LaMa, builds a re-pasted control, runs your model through a small adapter, and reports
how often predictions fall on hands and whether erasing a hand moves them.

You need a folder of images, `persons.csv` (`image,person,head_x0,head_y0,head_x1,head_y1`, head boxes in pixels) and,
if you have gaze annotations, `gaze.csv` (`image,person,x,y`, pixels). If you give gaze annotations, the tool skips every person
who is looking at a hand (any annotated gaze point within 0.05 of a hand box, in normalized coordinates). For everyone tested,
a prediction on a hand is then a mistake.

```bash
cd tools/handbias_check

# 0. environments (once) and the MediaPipe hand model; SAM and LaMa weights download on first use
conda env create -f ../../environments/conda_handdetect.yml
conda env create -f ../../environments/conda_inpaint.yml
conda env create -f ../../environments/conda_analysis.yml
wget https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

# 1. detect hands and select people (CPU)
conda activate handdetect
python detect_hands.py --images IMAGES --persons persons.csv --gaze gaze.csv \
       --hand-model hand_landmarker.task --out work/detect

# 2. erase the hands and build the re-pasted control (GPU); then look through work/edits/qa/
conda activate inpaint
python make_edits.py --images IMAGES --detections work/detect --out work/edits

# 3. run your model in its own environment, through an adapter (see adapters/gazelle.py).
#    Example: Gaze-LLE, the official code at the commit we used and its released ViT-B checkpoint (as in the paper)
git clone https://github.com/fkryan/gazelle ../../third_party/gazelle
git -C ../../third_party/gazelle checkout 2d78f9f3bd2a5db360354954ec1a4c526ee8ab55
wget https://github.com/fkryan/gazelle/releases/download/v1.0.0/gazelle_dinov2_vitb14.pt
conda env create -f ../../environments/conda_gazelle.yml
conda activate gazelle
GAZELLE_REPO=../../third_party/gazelle GAZELLE_CKPT=gazelle_dinov2_vitb14.pt \
python run_model.py --edits work/edits --adapter adapters/gazelle.py --out work/run_gazelle

# 4. score (several models: repeat --model NAME=DIR)
conda activate analysis
python score.py --edits work/edits --model Gaze-LLE=work/run_gazelle --gaze gaze.csv --out work/scores
cat work/scores/SUMMARY.md
```

To test another model, write an adapter: a Python file with `load(device)` that returns `predict(image, head_box)`, taking a
PIL image and the head box normalized to [0, 1] and returning the model's heatmap as a 2D array. Details are in
[`tools/handbias_check/README.md`](tools/handbias_check/README.md).
The tool runs the erasure test only. The paper's other tests (moving the hand across the scene and replacing it with other
objects) need controlled scenes in which the hand and the gaze target are apart by construction, and placements checked by
eye, so they are not offered for arbitrary images. The 52 GWI photographs are held out so that they stay an unseen test; to have
a model evaluated on GWI with all the tests of the paper, see [`data/README.md`](data/README.md).

## Repository layout

| Path | Contents |
|---|---|
| `paper/main/`, `paper/supp/` | one folder per figure and table (Figs. 1-6, S1-S14; Tables 1-2, S1-S18): code, data, README |
| `paper/README.md` | index of all figures and tables, how each was verified, provenance notes |
| `pipeline/1_masks_and_annotations/` | hand, object and person masks for the GWI photographs |
| `pipeline/2_image_manipulations/` | erasure, controls, hand relocation, object substitution, salience |
| `pipeline/3_model_inference/` | the ten models on every image set |
| `pipeline/4_gazefollow_test_erasure/` | erasing non-target hands in GazeFollow test images |
| `pipeline/5_training_data_intervention/` | hand statistics, training splits, Gaze-LLE and ViTGaze retraining ([step-by-step guide](pipeline/5_training_data_intervention/README.md)) |
| `annotations/` | GWI boxes: head, target, related object, non-gazed object, hand and held object |
| `environments/` | the conda / pip environments we used |
| `third_party/` | the model repositories and commits we used |
| `tools/handbias_check/` | hand-bias test for any gaze model on any images |
| `data/human/` | human click data of both studies (lab and online), with a column guide |
| `data/` | what is released and what is held out |

## Reproducing the paper's numbers

Every table rebuilds from the CSV files in this repository, on a laptop (no GPU, no downloads):

```bash
conda env create -f environments/conda_analysis.yml && conda activate analysis
cd paper/main/tab1_hand_bias && python code/make_table.py      # prints Table 1; the same works in every tab* folder
```

Figs. 4, 5, S4 and S5 also redraw from the repository (`bash paper/main/fig4_gradient_hand/reproduce.sh`). The other figures
show GWI photographs or model heatmaps, which are not in this repository.

To re-run the whole analysis from the images (model inference, image edits, statistics), the scripts are in `pipeline/`
(`pipeline/README.md` lists every stage in order), with the model repositories in `third_party/` (`third_party/README.md`)
and the environments in `environments/`. Running them on GWI needs the photographs, which are held out
([`data/README.md`](data/README.md)); the GazeFollow parts run on GazeFollow itself. Scripts are run from the repository root;
shell scripts use `$HANDBIAS_ROOT` (default: the current directory) and `$CONDA_ENVS`. Point measures use the center of the
highest-valued heatmap cell for every model (Supplementary Sec. C).

## Retraining without hand-target images

To retrain Gaze-LLE or ViTGaze on the three GazeFollow training sets of Sec. 4.6 (full; no-hand, without the 14,885 images
whose target is in or near a hand; random, without the same number of random images), follow
[`pipeline/5_training_data_intervention/README.md`](pipeline/5_training_data_intervention/README.md). It gives the lists of
removed images, the commands, the training settings and the checkpoints we kept. Both models are trained with their released
code; only the training data change.

## Human data

The click data of both human studies (lab, n = 50; online, n = 175) are in [`data/human/`](data/human/), in de-identified
form, with a description of every column in [`data/human/README.md`](data/human/README.md).
[`human_pooled_clicks.csv`](data/human/human_pooled_clicks.csv) has every click of both studies
(5,850; image, condition, x, y in pixels, and whether it fell on the hand or the target); the per-study files add the region
of every click, and `human_online_demographics.csv` the age, sex and country of the online participants. The clicks are scored
against the target and object boxes in [`annotations/`](annotations/) and the detected hand boxes in
[`shifts.csv`](paper/main/tab1_hand_bias/data/gwi_shift_v4/shifts.csv) (rows with `cond` = `original`). Participant IDs are
replaced by pseudonyms (lab `P001`-`P050`, online `P051`-`P225`) used consistently across files; Prolific IDs, session time stamps and demographic fields
not reported in the paper are removed. All participants gave informed consent, and the protocols were approved by the
institutional review board.

<a id="citation"></a>
## Citation

If you use this code, the GWI dataset or the human data, please cite our paper:

```bibtex
@article{karmakar2026handbias,
  title   = {Models, but Not Humans, Show a Hand Bias in Gaze Target Estimation},
  author  = {Karmakar, Srijita and Wen, Ziqi and Eckstein, Miguel P.},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

Code in this repository: MIT License (`LICENSE`). Files taken from other projects keep their licenses (`third_party/README.md`).
