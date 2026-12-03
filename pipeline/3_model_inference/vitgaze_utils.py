"""
Shared loader/predict helpers for ViTGaze, used by the natural test-set and
GWI eval scripts.

ViTGaze's upstream source (github.com/hustvl/ViTGaze, mirrored with weights
at huggingface.co/yhsong/ViTGaze) hard-imports detectron2 for two symbols
only -- Registry (a decorator-based lookup table) and Backbone (a tagging
base class) -- never for its LazyConfig/training machinery. Rather than
install the full detectron2 build, vitgaze_shim/ provides minimal
stand-ins for just those two symbols so the unmodified upstream modeling
code imports and runs normally.

The exact constructor kwargs below were reverse-engineered by merging
configs/common/model.py (defaults) with configs/gazefollow.py (overrides)
by hand, then verified against pretrained/gazefollow.pth's actual
state_dict keys/shapes (pam.aux_embed present -> use_aux_loss=True,
3-stage UpSampleConv regressor, SimpleMlp classifier, dinov2_small
backbone with cls+mask tokens) -- see chat history for the derivation.
"""
import sys
import torch
import omegaconf
import collections

REPO_ROOT = 'third_party/ViTGaze'
SHIM_ROOT = 'vitgaze_shim'
CKPT = f'{REPO_ROOT}/pretrained/gazefollow.pth'
INPUT_SIZE = 434
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

if SHIM_ROOT not in sys.path:
    sys.path.insert(0, SHIM_ROOT)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from modeling.backbone import build_backbone
from modeling.patch_attention import build_pam
from modeling.head import build_heatmap_head, build_inout_head
from modeling.criterion import GazeMapperCriterion
from modeling.meta_arch import GazeAttentionMapper
from data.data_utils import get_transform, get_head_box_channel

torch.serialization.add_safe_globals([
    omegaconf.listconfig.ListConfig, omegaconf.base.ContainerMetadata, omegaconf.nodes.AnyNode,
    omegaconf.base.Metadata, omegaconf.dictconfig.DictConfig, __import__('typing').Any,
    list, dict, tuple, int, str, bool, float, type(None), set, frozenset,
    collections.defaultdict, collections.OrderedDict,
])


def build_model():
    backbone = build_backbone(
        name="dinov2_small", out_attn=[2, 5, 8, 11],
        return_softmax_attn=True, use_cls_token=True, use_mask_token=True,
    )
    pam = build_pam(name="PatchPAM", patch_size=14, embed_dim=8, use_aux_loss=True)
    regressor = build_heatmap_head(
        name="UpSampleConv", in_channel=24, dim=24, use_conv=False, feat_type="attn",
        deconv_cfgs=[
            dict(in_channels=24, out_channels=16, kernel_size=3, stride=1, padding=1),
            dict(in_channels=16, out_channels=8, kernel_size=3, stride=1, padding=1),
            dict(in_channels=8, out_channels=1, kernel_size=3, stride=1, padding=1),
        ],
    )
    classifier = build_inout_head(name="SimpleMlp", in_channel=384)
    criterion = GazeMapperCriterion(use_aux_loss=True, aux_weight=100, aux_head_thres=0.05, use_focal_loss=True)
    return GazeAttentionMapper(
        backbone=backbone, regressor=regressor, classifier=classifier,
        criterion=criterion, pam=pam, use_aux_loss=True, device="cuda",
    )


def load_model(device='cuda'):
    model = build_model()
    ckpt = torch.load(CKPT, map_location='cpu', weights_only=True)
    model.load_state_dict(ckpt['model'])
    model.device = torch.device(device)
    return model.to(device).eval()


def make_inputs(image_pil, head_bbox_px, device='cuda'):
    """image_pil: PIL image (already at whatever size head_bbox_px is in pixel coords of).
    head_bbox_px: (x_min, y_min, x_max, y_max) in pixel coords of image_pil."""
    transform = get_transform(INPUT_SIZE, MEAN, STD)
    W, H = image_pil.size
    x_min, y_min, x_max, y_max = head_bbox_px
    head_channel = get_head_box_channel(
        x_min, y_min, x_max, y_max, W, H, resolution=INPUT_SIZE, coordconv=False,
    ).unsqueeze(0).unsqueeze(0)  # (1,1,INPUT_SIZE,INPUT_SIZE)
    img_t = transform(image_pil).unsqueeze(0)  # (1,3,INPUT_SIZE,INPUT_SIZE)
    return {
        "images": img_t.to(device),
        "head_channels": head_channel.to(device),
    }


@torch.no_grad()
def predict(model, image_pil, head_bbox_px, device='cuda'):
    """Returns (heatmap_2d_numpy, inout_prob_float)."""
    inputs = make_inputs(image_pil, head_bbox_px, device)
    heatmaps, inouts = model(inputs)
    hm = heatmaps.squeeze(0).squeeze(0).detach().float().cpu().numpy()
    inout = float(inouts.squeeze().detach().cpu())
    return hm, inout
