"""
Shared loader/predict helpers for GazeAnywhere, used by both the natural
test-set script and the GWI script (two prompt-source variants of the
former, one variant of the latter -- all three need identical model
plumbing, including two upstream workarounds):

  1. The repo clone at REPO_ROOT must be on sys.path before the model's
     trust_remote_code modules import `modeling.backbone` etc. (absolute
     imports, not relative -- see modeling_gazeanywhere.py).
  2. build_gaze_model() hardcodes device="cpu" on the inner
     GazeAnywhereModelMapper, so inference_from_tokens() silently moves
     tensors back to CPU even after the outer HF model is moved to CUDA.
     Patched by overwriting model.gaze_model.device post-load.
"""
import sys
import torch
from transformers import AutoModel, AutoProcessor

WEIGHTS = 'third_party/GazeAnywhere/weights'
REPO_ROOT = 'third_party/GazeAnywhere'

if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def load_model(device='cuda'):
    processor = AutoProcessor.from_pretrained(WEIGHTS, trust_remote_code=True)
    model = AutoModel.from_pretrained(WEIGHTS, trust_remote_code=True).to(device).eval()
    model.gaze_model.device = torch.device(device)
    return model, processor


@torch.no_grad()
def predict(model, processor, image, text, device='cuda'):
    """Returns dict with gaze (x,y px), inout, inout_score, head_bbox (px),
    heatmap (np.ndarray, resized to original image size)."""
    inputs = processor(images=image, text=text, return_tensors='pt')
    inputs = {k: v.to(device) if hasattr(v, 'to') else v for k, v in inputs.items()}
    outputs = model(**inputs)
    result = processor.post_process_gaze_estimation(
        outputs, target_sizes=inputs['original_sizes'].tolist(), use_dark_inference=True,
    )[0]
    return result
