"""
Minimal single-person Sharingan loader/predictor, analogous to vitgaze_utils.py
and gazeanywhere_utils.py. Skips the repo's own head-detector/tracker since
GazeFollow/GWI already give us ground-truth head boxes -- we build the model
input sample directly, following the exact preprocessing in demo.py's
predict_gaze() (image resize to 224x224 + normalize, head crop resize to
224x224 + normalize, head bbox normalized to [0,1]).
"""
import sys
import torch
import torchvision.transforms.functional as TF

SHARINGAN_REPO = 'third_party/sharingan'
if SHARINGAN_REPO not in sys.path:
    sys.path.insert(0, SHARINGAN_REPO)

from src.modeling.sharingan import Sharingan
from src.utils.common import spatial_argmax2d, square_bbox

IMG_MEAN = [0.44232, 0.40506, 0.36457]
IMG_STD = [0.28674, 0.27776, 0.27995]

CKPT_PATH = f'{SHARINGAN_REPO}/checkpoints/gazefollow.pt'


def load_model(device, ckpt_path=CKPT_PATH):
    model = Sharingan(
        patch_size=16, token_dim=768, image_size=224, gaze_feature_dim=512,
        encoder_depth=12, encoder_num_heads=12, encoder_num_global_tokens=0,
        encoder_mlp_ratio=4.0, encoder_use_qkv_bias=True, encoder_drop_rate=0.0,
        encoder_attn_drop_rate=0.0, encoder_drop_path_rate=0.0,
        decoder_feature_dim=128, decoder_hooks=[2, 5, 8, 11],
        decoder_hidden_dims=[48, 96, 192, 384], decoder_use_bn=True,
    )
    checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    checkpoint = {name.replace('model.', ''): value for name, value in checkpoint['state_dict'].items()}
    model.load_state_dict(checkpoint, strict=True)
    model.eval()
    model.to(device)
    return model


def predict(model, image, head_bbox_px, device):
    """
    image: PIL.Image (RGB)
    head_bbox_px: (xmin, ymin, xmax, ymax) in PIXEL coords
    Returns (pred_x, pred_y) normalized to [0,1] in the ORIGINAL image frame.
    """
    img_w, img_h = image.size
    head_bbox = torch.tensor([head_bbox_px], dtype=torch.float32)
    t_head_bbox = square_bbox(head_bbox, img_w, img_h)

    head_crop = TF.resize(TF.to_tensor(image.crop(t_head_bbox[0].numpy())), (224, 224))
    head_crop = TF.normalize(head_crop.unsqueeze(0), mean=IMG_MEAN, std=IMG_STD)

    img_t = TF.to_tensor(image)
    img_t = TF.resize(img_t, (224, 224))
    img_t = TF.normalize(img_t, mean=IMG_MEAN, std=IMG_STD)

    scale = torch.tensor([img_w, img_h, img_w, img_h], dtype=torch.float32)
    t_head_bbox_norm = t_head_bbox / scale

    sample = {
        'image': img_t.unsqueeze(0).to(device),
        'heads': head_crop.unsqueeze(0).to(device),
        'head_bboxes': t_head_bbox_norm.unsqueeze(0).to(device),
    }

    with torch.no_grad():
        gaze_vecs, gaze_heatmaps, inouts = model(sample)
        gaze_heatmaps = gaze_heatmaps.squeeze(0).cpu()
        gaze_points = spatial_argmax2d(gaze_heatmaps, normalize=True)

    pred_x, pred_y = gaze_points[0].tolist()
    return pred_x, pred_y
