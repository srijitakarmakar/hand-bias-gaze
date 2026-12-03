# GWI annotations

`Bounding_boxes_out_v2.csv` gives, for each of the 52 GWI photographs, the boxes used in the paper: the gazer's head, the
gaze target (`GazedObj`), the related object, the non-gazed object and the hand-held object. All boxes are in pixels of the
750 x 600 px photographs.

`Bounding_boxes_out.csv` is the original annotation file. In `v2`, the `GazedObj` and `NonGazedObj` boxes of scenes 1 and 6
(`scene1image1_yes`, `scene1image2_no`, `scene6image1_yes`, `scene6image2_no`) are swapped, so that the target is the laptop
(scene 1) and the paper towel roll (scene 6), as the human gaze judgments indicate. All other rows are identical. The paper
uses `v2`.
