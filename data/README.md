# Data

**The 52 GWI photographs are held out.** We keep them, and every image made from them (the edited versions and the hand
masks), off the internet so that GWI stays an unseen test for future models. To evaluate a model on GWI, contact the first
author (srijita@ucsb.edu) with the model, or an adapter for it as in `tools/handbias_check/adapters/`; we run it and send
back the GWI measures of the paper (erasure, moving the hand, object substitution and the comparison with humans). To test a model for hand bias on your own images, use `tools/handbias_check/`.

Public, in this repository: the GWI annotations (`annotations/`) and the human click data (with pseudonymous participant IDs;
`paper/supp/tabS01_human_judgments/data/`). Model outputs on GWI (predicted points and heatmaps) and the GazeFollow-test erasure
images are planned for a later release, which unpacks at the **repository root** so that the project-relative paths used by
the scripts resolve without changes. The folders, for reference:

| Path | Contents |
|---|---|
| `data/gwi_originals/` | the 52 GWI photographs (26 scenes, object in hand `*_yes` / empty hand `*_no`), 750 x 600 px: **held out** |
| `annotations/` | already in this repository: head, target, related-object, non-gazed-object and hand-object boxes (`Bounding_boxes_out_v2.csv`; see `annotations/README.md`) |
| `hand_masks_v2_candidates/` | hand and held-object masks (MediaPipe + SAM, checked by hand): **held out** |
| `gwi_erasure_v3/`, `gwi_bgpatch/` | hand erased, re-pasted control, background-patch control: **held out** |
| `gwi_shift_v4/`, `gwi_shift_r2/`, `gwi_gradient_h/` | hand relocation: round 1, round 2, horizontal gradient: **held out** |
| `gwi_apple_*`, `gwi_{mug,phone,plant}_*`, `gwi_noise_square/` | object substitutions (plain, matched, gray, scrambled; noise patch): **held out** |
| `results_v5/`, `results_v6/` | model outputs for every image set: predicted points (`points_<model>.csv`) and heatmaps (`heatmaps_<model>.npz`), and the analysis CSVs |
| `gf_erasure/` | GazeFollow test images with non-target hands erased, and their re-pasted controls (Sec. E) |
| human studies | click data of the lab (n = 50) and online (n = 175) studies, with pseudonymous participant IDs (also in `paper/supp/tabS01_human_judgments/data/`) |

Each figure or table folder lists the files it reads that are not in this repository, in `data/IN_DATA_RELEASE.txt`. Tables rebuild from the repository alone; figures that show GWI images need the held-out photographs.

GazeFollow itself is not redistributed. Download it from its authors and place it at `data/gazefollow/`
(the version with head boxes released with Chong et al., 2020). The training sets of Sec. 4.6 are rebuilt from it with
`pipeline/5_training_data_intervention/splits/make_splits.py`.

Everyone photographed consented to publication of the images. All human participants gave informed consent, and the protocols
were approved by the institutional review board.
