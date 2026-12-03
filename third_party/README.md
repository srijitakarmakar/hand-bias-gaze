# Third-party code

The models and tools we evaluated are used unmodified from their official repositories, with their released checkpoints.
Clone them here, at the versions we used, so that the paths in our scripts (`third_party/<name>`) resolve:

| Folder | Repository | Commit we used | Used for |
|---|---|---|---|
| `gazelle` | https://github.com/fkryan/gazelle | `2d78f9f3bd2a5db360354954ec1a4c526ee8ab55` | Gaze-LLE inference and retraining |
| `ViTGaze` | https://github.com/hustvl/ViTGaze (we used the copy at https://huggingface.co/yhsong/ViTGaze) | `8e7ec9f5d2deec19bce775bbd5032f28e380dddc` (Hugging Face) | ViTGaze inference and retraining |
| `GazeAnywhere` | https://github.com/IrohXu/GazeAnywhere | `9616d17405f39ae1f4e03db2e30e1919ae1e8485` | GazeAnywhere inference |
| `PAGE` | https://github.com/OctopusWen/PaGE | `4352beaddbd8d2942a6b0152f4d83ac7090f5f5c` | PAGE inference |
| `attention-target-detection` | https://github.com/ejcgt/attention-target-detection | `acd264a3c9e6002b71244dea8c1873e5c5818500` | Chong et al. inference |
| `sharingan` | https://github.com/idiap/sharingan | `006b69dfb70e83aa8b073d0a8ead10325022f687` | Sharingan inference |

Also needed:

- `mediapipe/hand_landmarker.task`: the MediaPipe Hands model (https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker).
- `sharingan_data/GazeFollow-head`: the head detections released by the Sharingan authors, used by its official GazeFollow test protocol.
- LaMa (inpainting) and SAM (masks): see `pipeline/1_masks_and_annotations` and `pipeline/2_image_manipulations`.
- Qwen3-VL-8B-Instruct and InternVL3-8B are downloaded from Hugging Face (`Qwen/Qwen3-VL-8B-Instruct`, `OpenGVLab/InternVL3-8B`) into `hf_cache/`.

Each repository's own license applies to its code and checkpoints.

## Files in this repository that come from these projects

- `pipeline/5_training_data_intervention/train_gazefollow.py`: Gaze-LLE's `scripts/train_gazefollow.py` (MIT License, Copyright (c) 2024 Fiona Ryan). `train_gazefollow_seed.py` is the same script with a `--seed` argument (the only change).
- `pipeline/5_training_data_intervention/vitgaze/` (`configs_common/`, `gazefollow.py`, `gazefollow_518.py`, `ViTGaze_tools_train.py`): ViTGaze's training configs and script (MIT License, Copyright (c) 2024 HUST Vision Lab), with the data paths and dataset sizes of our training sets. The same files are in `paper/supp/tabS17_vitgaze_retrain/code/training/`.
