# Human gaze judgments on GWI

Two groups judged the 52 GWI photographs with the same task: "click where the person in the image is looking at". Each
participant saw 26 photographs, one version of each scene (object held or empty hand). Details are in Supplementary Sec. A.

| File | Rows | Contents |
|---|---|---|
| `human_pooled_clicks.csv` | 5,850 | every click of both studies as analyzed in the paper (Table 1, Table S1) |
| `human_clicks_lab.csv` | 1,300 | lab study: 50 participants (`P001`-`P050`) |
| `human_clicks_online.csv` | 4,550 | online study (Prolific): 175 participants (`P051`-`P225`), as recorded |
| `human_clicks_online_rescored.csv` | 4,550 | online study, scored against the final boxes (use this, not the file above, for hand and target) |
| `human_online_demographics.csv` | 175 | online participants: list, age, sex, country of residence |

Columns:

- `participant`: pseudonym, consistent across files. `study`: `lab` or `online`.
- `image`, `scene`: GWI photograph (`scene<k>image<n>_<yes|no>.png`). `condition`: `present` (object in hand) or `absent` (empty hand).
- `x`, `y`: click position in pixels of the 750 x 600 photograph. `x_display`, `y_display` (online): position on the participant's screen.
- `region`: what the click fell on: `hand`, `gazed` (the gaze target), `context` (the related object next to the target),
  `nongazed` (the other object), `head`, `none` (none of these), `off image`.
- `hand`, `target` (pooled, rescored): click inside the detected hand box / the gaze target box.
- `list` (online): which of two counterbalanced image lists the participant saw (`V1`, `V2`). `trial`: trial number.
- `in_*`, `category`, `inattentive`, `task`, `part`: columns of the original scoring, kept as recorded.

The boxes are in `../../annotations/` (target and objects) and, for the detected hand boxes,
`../../paper/main/tab1_hand_bias/data/gwi_shift_v4/shifts.csv` (rows with `cond` = `original`). The GWI photographs themselves
are held out (`../README.md`).

Participant IDs were replaced by pseudonyms; Prolific IDs, session time stamps and demographic fields not reported in the
paper were removed. One online participant started the study twice; only the first session is included. All participants gave
informed consent, and the protocols were approved by the institutional review board.

These files are also copied into the figure and table folders that use them (e.g. `paper/supp/tabS01_human_judgments/data/`),
so that each folder runs on its own.
