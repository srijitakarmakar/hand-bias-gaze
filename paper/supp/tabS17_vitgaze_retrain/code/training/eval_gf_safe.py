"""Stock ViTGaze GazeFollow evaluation (tools/eval_on_gazefollow.py: do_test unchanged, same config/args as val.sh) with one
environment fix: torch>=2.6 defaults torch.load to weights_only=True, which rejects the omegaconf objects detectron2 stores in
checkpoints. We load with weights_only=True plus an allowlist of those types (as vitgaze_utils.py) instead of the stock bare
torch.load. The model weights loaded are identical."""
import sys, argparse, collections, typing, torch, omegaconf
sys.path.insert(0, 'third_party/ViTGaze/tools'); sys.path.insert(0, 'third_party/ViTGaze')
from detectron2.config import instantiate, LazyConfig
from eval_on_gazefollow import do_test
torch.serialization.add_safe_globals([omegaconf.listconfig.ListConfig, omegaconf.base.ContainerMetadata, omegaconf.nodes.AnyNode,
    omegaconf.base.Metadata, omegaconf.dictconfig.DictConfig, typing.Any, list, dict, tuple, int, str, bool, float, type(None),
    set, frozenset, collections.defaultdict, collections.OrderedDict])
p = argparse.ArgumentParser(); p.add_argument('--config_file'); p.add_argument('--model_weights'); p.add_argument('--use_dark_inference', action='store_true')
a = p.parse_args(); cfg = LazyConfig.load(a.config_file); model = instantiate(cfg.model)
model.load_state_dict(torch.load(a.model_weights, map_location='cpu', weights_only=True)['model']); model.to(cfg.train.device)
do_test(cfg, model, use_dark_inference=a.use_dark_inference)
