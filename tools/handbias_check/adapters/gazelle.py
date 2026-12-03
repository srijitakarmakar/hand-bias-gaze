"""Adapter for Gaze-LLE (https://github.com/fkryan/gazelle), released ViT-B checkpoint, as run in the paper.

Environment: environments/conda_gazelle.yml, with the Gaze-LLE repository on the Python path
(set GAZELLE_REPO; default third_party/gazelle). Checkpoint: set GAZELLE_CKPT (default: gazelle_dinov2_vitb14.pt, the released
ViT-B model: https://github.com/fkryan/gazelle/releases/download/v1.0.0/gazelle_dinov2_vitb14.pt).
"""
import os, sys
import torch

def load(device):
    sys.path.insert(0, os.environ.get('GAZELLE_REPO', 'third_party/gazelle'))
    from gazelle.model import get_gazelle_model
    model, tf = get_gazelle_model('gazelle_dinov2_vitb14')
    model.load_gazelle_state_dict(torch.load(os.environ.get('GAZELLE_CKPT', 'gazelle_dinov2_vitb14.pt'), map_location='cpu'))
    model = model.eval().to(device)

    def predict(image, head_box):
        with torch.no_grad():
            out = model({'images': tf(image).unsqueeze(0).to(device), 'bboxes': [[tuple(head_box)]]})
        return out['heatmap'][0][0].cpu().numpy()   # 64 x 64
    return predict
