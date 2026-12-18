"""Surface ink detectors for the Studio and organizer checkpoints."""

import hashlib
from itertools import product
import sys

import numpy as np

from pipeline.profiles import ROOT


LOSO = ROOT / "checkpoints/organizer/loso0139-base_seed42.pth"
LOSO_SHA = "598e65ae7d6655d0e51dbca8dde5280887ed2e309587e64cd3028914ce0364bf"
INK_SHA = "e635558ae6a1a807a7e5ec1e83adfd45bc3c0ac53883ea43f1d4e085d62a9cab"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class SurfaceDetector:
    def __init__(self, name):
        import torch

        from pipeline.infer import STUDIO_CHECKPOINT_SHA256, load_studio_model

        self.name = name
        self.torch = torch
        if name == "studio":
            _, self.model = load_studio_model(torch)
            self.sha256 = STUDIO_CHECKPOINT_SHA256
            self.width = 128
            self.offsets = np.arange(7, -9, -1)
            self.preprocess = lambda tile: np.minimum(tile, 200).astype(np.float32) / 255
            return

        path, expected = (LOSO, LOSO_SHA) if name == "loso0139" else (
            ROOT / "checkpoints/organizer/step-075000.pth", INK_SHA)
        self.sha256 = sha256(path)
        if self.sha256 != expected:
            raise ValueError(f"Unexpected surface checkpoint digest: {path}")
        upstream = ROOT / "checkpoints/organizer/villa-ink"
        sys.path[:0] = [str(upstream / x) for x in ("ink-detection", "vesuvius/src")]
        from koine_machines.inference.infer import (
            TargetHeadWrapper, inference_depth_from_config, infer_target_name_from_config,
            normalize_training_config_for_inference, roi_size_from_config,
        )
        from koine_machines.models.input_padding import configured_input_pad_depth
        from koine_machines.models.make_model import make_model
        from vesuvius.image_proc.intensity.normalization import normalize_robust

        state = torch.load(path, map_location="cpu", weights_only=False)
        cfg = normalize_training_config_for_inference(state["config"])
        model = make_model(cfg)
        model.load_state_dict(state["model"], strict=True)
        self.model = TargetHeadWrapper(model, target_name=infer_target_name_from_config(cfg),
                                       input_pad_depth_to=configured_input_pad_depth(cfg)).cuda().eval()
        self.width = roi_size_from_config(cfg)
        if inference_depth_from_config(cfg) != 17:
            raise ValueError("Expected the released 17-plane ink_9um recipe")
        self.offsets = np.arange(-8, 9)
        self.preprocess = normalize_robust

    def predict(self, stack, valid):
        from pipeline.infer import studio_hann

        torch = self.torch
        width = self.width
        stride = 96 if self.name == "studio" else width // 2
        height, columns = valid.shape
        starts = [sorted({*range(0, max(1, n - width), stride), max(0, n - width)})
                  for n in valid.shape]
        acc = np.zeros(valid.shape, np.float32)
        weights = np.zeros_like(acc)
        hann = studio_hann(width)
        regions = [np.s_[y:min(y + width, height), x:min(x + width, columns)]
                   for y, x in product(*starts) if valid[y:y + width, x:x + width].any()]
        for first in range(0, len(regions), 4):
            group = regions[first:first + 4]
            tiles = []
            for region in group:
                tile = stack[(slice(None), *region)]
                h, w = tile.shape[1:]
                tile = np.pad(tile, ((0, 0), (0, width - h), (0, width - w)), mode="edge")
                tiles.append(self.preprocess(tile))
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                raw = self.model(torch.from_numpy(np.stack(tiles))[:, None].cuda()).float()
                if raw.shape != (len(group), 1, width, width):
                    raise ValueError(f"Unexpected surface detector output {raw.shape}")
                values = raw[:, 0].sigmoid().cpu().numpy()
            for region, prediction in zip(group, values):
                h, w = acc[region].shape
                blend = hann[:h, :w]
                acc[region] += prediction[:h, :w] * blend
                weights[region] += blend
        return np.divide(acc, weights, out=acc, where=weights > 0)
