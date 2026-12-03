# handbias_check: test a gaze model for hand bias on your own images

This tool runs the counterfactual erasure test of the paper (Supplementary Sec. E) on any set of images with annotated people.
It detects the hands, erases them, and builds a re-pasted control. It then asks whether the model's predictions move off the
hands when only the hand is removed.

## What it measures

- **Point on hand:** the share of images whose predicted point (the center of the highest-valued heatmap cell) falls in a hand box.
- **Heatmap share:** the share of the heatmap mass inside the hand boxes. **Chance** is the hand boxes' share of the image, which is what a uniform heatmap would score.
- **Erasure test:** both measures on the **re-pasted** image versus the **erased** image. The two images differ only in the hand: both are inpainted, and the re-pasted one has the original hand put back. A drop from re-pasted to erased means the hand itself attracts the model's predictions.

On natural images a prediction on a hand is not necessarily wrong, because people often do look at their hands. Give gaze
annotations (`--gaze`) whenever you have them. The tool then skips every person who is looking at a hand (any annotated gaze
point within 0.05 of a hand box, in normalized coordinates). For everyone tested, a prediction on a hand is then a mistake,
and no erased hand is a hand someone was looking at. Without annotations, every person in an
image with a hand is tested; read the raw rates with care and rely on the erasure test.

The tool runs the erasure test only. Moving the hand across the scene and replacing it with other objects (the other tests of
the paper) need controlled scenes and placements checked by eye. For those tests on the held-out GWI photographs, see
`../../data/README.md` (evaluation on request).

## Inputs

- A folder of images.
- `persons.csv`, one row per person to test: `image,person,head_x0,head_y0,head_x1,head_y1` (head box in pixels).
- Optional `gaze.csv`, one row per annotated gaze point: `image,person,x,y` (pixels).

## Steps

```bash
# 1. hands (CPU; environments/conda_handdetect.yml)
python detect_hands.py --images IMAGES --persons persons.csv --gaze gaze.csv \
       --hand-model hand_landmarker.task --out work/detect
# 2. erase and re-paste (GPU; environments/conda_inpaint.yml); then look through work/edits/qa/
python make_edits.py --images IMAGES --detections work/detect --out work/edits
# 3. your model (its own environment; write an adapter like adapters/gazelle.py). For Gaze-LLE: clone
#    https://github.com/fkryan/gazelle to ../../third_party/gazelle and download its checkpoint
#    https://github.com/fkryan/gazelle/releases/download/v1.0.0/gazelle_dinov2_vitb14.pt into this folder
GAZELLE_REPO=../../third_party/gazelle GAZELLE_CKPT=gazelle_dinov2_vitb14.pt \
python run_model.py --edits work/edits --adapter adapters/gazelle.py --out work/run_gazelle
# 4. scores (environments/conda_analysis.yml)
python score.py --edits work/edits --model Gaze-LLE=work/run_gazelle --gaze gaze.csv --out work/scores
```

`work/scores/SUMMARY.md` gives, for every image (ALL) and for photos with a single annotated person (SINGLE), the point and
heatmap measures on the original, re-pasted and erased images, with the tests of re-pasted vs. erased. These are photo-level
Wilcoxon tests (ALL), or exact McNemar and Wilcoxon tests over images (SINGLE), with Benjamini-Hochberg correction across the
models scored together. `summary.csv` also has original vs. erased and, with `--gaze`, the minimum L2 error.

An adapter is a Python file with `load(device)`, which returns `predict(image, head_box)`. `predict` takes a PIL image and the
head box normalized to [0, 1], and returns the model's heatmap as a 2D array.
