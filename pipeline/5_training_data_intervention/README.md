# Retraining without hand-target images (Sec. 4.6, Supplementary Sec. F)

We retrain two architectures with their released training code, twice each, on three versions of the GazeFollow training set:

| Set | Training images | What is removed |
|---|---|---|
| `full` | 117,727 (124,095 annotated heads) | nothing |
| `nohand` | 102,842 | the 14,885 single-person images (12.6%) whose gaze target lies in, or within 0.05 (normalized) of, a MediaPipe hand box (landmark extent padded by 0.02) |
| `randomctrl` | 102,842 | the same number of other single-person images, chosen at random (seed 0), matched for in-frame and out-of-frame targets |

No pixels are masked: whole images are removed. The lists of removed images are in `splits/`.

| | Gaze-LLE | ViTGaze |
|---|---|---|
| Code | [fkryan/gazelle](https://github.com/fkryan/gazelle) at `2d78f9f`, `scripts/train_gazefollow.py` (only change: a `--seed` option) | [ViTGaze](https://huggingface.co/yhsong/ViTGaze) at `8e7ec9f`, stock `tools/train.py` and configs (only change: the data root is read from `VITGAZE_DATA_ROOT`) |
| Backbone | DINOv2 ViT-B/14, frozen | DINOv2 ViT-S/14, fine-tuned |
| Schedule | 15 epochs, batch 60, Adam, lr 1e-3 with cosine decay to 1e-7 | stage 1: 14 epochs at 434 px; stage 2: 1 epoch at 518 px; batch 48 on 2 GPUs; iterations scaled to the size of each training set |
| Runs | seeds 0 and 1 | seeds 0 and 2 (seed 1 diverged) |
| Checkpoint kept | the epoch with the lowest GazeFollow-test minimum L2 (the script's own rule): epochs 14 / 13 / 11 (full / random / no-hand) in run 1; 14 / 13 / 12 in run 2 | the final checkpoint of stage 2 (ViTGaze's code does not evaluate during training) |
| Time per run (our GPUs) | about 10 h on 1 GPU, including the GazeFollow evaluation after every epoch | about 4.5 h on 2 GPUs (stage 1: 3.8 h; stage 2: 0.5 h) |

GWI was never used for training or checkpoint selection.

## Steps

Run from the repository root. GazeFollow is not redistributed: download it (the version with head boxes from Chong et al., 2020,
https://github.com/ejcgt/attention-target-detection#dataset) to `data/gazefollow/` (folders `train/`, `test2/` and the files
`train_annotations_release.txt`, `test_annotations_release.txt`).

### 1. Build the three training sets

```bash
# Gaze-LLE's preprocessing writes train_preprocessed.json and test_preprocessed.json into data/gazefollow/
git clone https://github.com/fkryan/gazelle third_party/gazelle && git -C third_party/gazelle checkout 2d78f9f3bd2a5db360354954ec1a4c526ee8ab55
conda env create -f environments/conda_gazelle.yml && conda activate gazelle
python third_party/gazelle/data_prep/preprocess_gazefollow.py --data_path data/gazefollow

# remove the listed images -> data/splits/{nohand,randomctrl}/ (train_preprocessed.json for Gaze-LLE, train_annotations_release.txt for ViTGaze)
python pipeline/5_training_data_intervention/splits/make_splits.py data/gazefollow data/splits

# give each set the images, the test files and (for ViTGaze) the head masks of the full set
mkdir -p data/splits/full
for f in train_preprocessed.json train_annotations_release.txt; do ln -sf $PWD/data/gazefollow/$f data/splits/full/; done
for S in full nohand randomctrl; do
  for f in train test2 head_masks test_preprocessed.json test_annotations_release.txt; do ln -sfn $PWD/data/gazefollow/$f data/splits/$S/$f; done
done
```

`make_splits.py` prints the number of images removed from each set (14,885). The hand statistics and the rule behind the lists
can be recomputed with `detect_train_hand_boxes.py` and `handhead_distance.py` (this folder).

### 2. Gaze-LLE

```bash
conda activate gazelle
cp pipeline/5_training_data_intervention/train_gazefollow_seed.py third_party/gazelle/scripts/
export WANDB_MODE=offline            # the script logs to Weights & Biases; offline mode needs no account
for SEED in 0 1; do for S in full nohand randomctrl; do
  python third_party/gazelle/scripts/train_gazefollow_seed.py --data_path data/splits/$S --seed $SEED \
         --ckpt_save_dir checkpoints/gazelle --exp_name ${S}_seed$SEED | tee log_${S}_seed$SEED.txt
done; done
```

Each run saves `epoch_<n>.pt` after every epoch and ends with `Completed training. Best Min L2 of ... obtained at epoch <n>`;
that epoch's checkpoint is the one we use.

### 3. ViTGaze

```bash
git clone https://huggingface.co/yhsong/ViTGaze third_party/ViTGaze && git -C third_party/ViTGaze checkout 8e7ec9f5d2deec19bce775bbd5032f28e380dddc
python -m venv envs/vitgaze_train && source envs/vitgaze_train/bin/activate && pip install -r environments/pip_vitgaze_train.txt
V=third_party/ViTGaze; T=pipeline/5_training_data_intervention/vitgaze

# our configs: stock, except that the data root comes from VITGAZE_DATA_ROOT
mkdir -p $V/configs_retrain/common && cp $T/configs_common/*.py $V/configs_retrain/common/ && cp $T/gazefollow.py $T/gazefollow_518.py $V/configs_retrain/

# DINOv2 ViT-S backbone in Detectron2 format (ViTGaze docs/train.md)
wget -P $V/pretrained https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth
python $V/scripts/convert_pth.py --src $V/pretrained/dinov2_vits14_pretrain.pth --dst $V/pretrained/dinov2_small.pth

# head masks for the auxiliary loss (stock script; it reads args.data_dir, which does not exist, so fix that one line first)
sed -i 's/plot_ori(label_path, args.data_dir)/plot_ori(label_path, args.dataset_dir)/' $V/scripts/gen_gazefollow_head_masks.py
python $V/scripts/gen_gazefollow_head_masks.py --dataset_dir data/gazefollow --subset train
python $V/scripts/gen_gazefollow_head_masks.py --dataset_dir data/gazefollow --subset test

# ViTGaze reads <VITGAZE_DATA_ROOT>/gazefollow/: one root per set
for S in full nohand randomctrl; do mkdir -p data/vitgaze_roots/$S && ln -sfn $PWD/data/splits/$S data/vitgaze_roots/$S/gazefollow; done

# train: stage 1 (434 px, 14 epochs) then stage 2 (518 px, 1 epoch). L = training heads, as in the stock config (126,000 for full);
# the smaller sets use the same number of passes: round(126000 * 109210 / 124095) = 110886
export CUDA_VISIBLE_DEVICES=0,1
for SEED in 0 2; do for S in full nohand randomctrl; do
  case $S in full) L=126000;; *) L=110886;; esac; O=$PWD/checkpoints/vitgaze/${S}_seed$SEED
  ( cd $V && export VITGAZE_DATA_ROOT=$OLDPWD/data/vitgaze_roots/$S &&
    python tools/train.py --config-file configs_retrain/gazefollow.py --num-gpus 2 train.output_dir=$O/stage1 train.seed=$SEED \
           train.max_iter=$((L*14/48)) train.log_period=$((L/4800)) train.checkpointer.period=$((L/48)) &&
    python tools/train.py --config-file configs_retrain/gazefollow_518.py --num-gpus 2 train.output_dir=$O/stage2 train.seed=$SEED \
           train.init_checkpoint=$O/stage1/model_final.pth \
           train.max_iter=$((L/32)) train.log_period=$((L/3200)) train.checkpointer.period=$((L/32)) )
done; done
```

The model we use is `checkpoints/vitgaze/<set>_seed<SEED>/stage2/model_final.pth`. With the stock settings some seeds diverge
early (the loss stays high); seed 1 did, which is why the second run uses seed 2.

### 4. Evaluate

- **GazeFollow test:** Gaze-LLE evaluates every epoch during training. For ViTGaze, `vitgaze/run_gf_eval.sh` runs ViTGaze's
  official evaluation (518 px, DARK read-out) on each checkpoint (Tables S16 and S17).
- **Hand bias on natural images:** run `tools/handbias_check/` with an adapter that loads your checkpoint
  (for Gaze-LLE: `GAZELLE_CKPT=checkpoints/gazelle/<run>/<date>/epoch_<n>.pt`).
- **GWI:** the photographs are held out; see `data/README.md` to have retrained checkpoints evaluated on GWI.

The scripts we ran for the paper, with the same settings plus job orchestration for our machines, are `vitgaze/train_set.sh`,
`vitgaze/train_set_seed.sh`, `vitgaze/chain_retina*.sh` and `vitgaze/run_v6_vitgaze_retrains.sh`; the training logs are in
`paper/supp/tabS16_retrain_summary/data/` (Gaze-LLE) and `paper/supp/tabS17_vitgaze_retrain/data/` (ViTGaze).
