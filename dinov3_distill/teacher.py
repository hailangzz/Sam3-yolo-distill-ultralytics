"""冻结的 DINOv3 教师: 输入 Ultralytics 的 batch["img"] (RGB, [0,1]), 输出 Patch 特征图。"""
import sys
from pathlib import Path

import torch
import torch.nn as nn

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class DINOv3Teacher(nn.Module):
    def __init__(self, repo: str | Path, weights: str | Path, arch: str = "vitb16", layers=(11,),
                 amp_dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        repo = str(Path(repo).resolve())
        if repo not in sys.path:
            sys.path.insert(0, repo)
        from dinov3.hub import backbones

        self.model = getattr(backbones, f"dinov3_{arch}")(pretrained=True, weights=str(Path(weights).resolve()))
        self.model.requires_grad_(False)
        self.layers = list(layers)
        self.amp_dtype = amp_dtype
        self.embed_dim = self.model.embed_dim
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.eval()

    def train(self, mode: bool = True):
        return super().train(False)

    # 用 no_grad 而不是 inference_mode: 输出要参与带梯度的蒸馏 loss 计算
    @torch.no_grad()
    def forward(self, img: torch.Tensor) -> list[torch.Tensor]:
        x = (img.float() - self.mean) / self.std
        with torch.autocast(device_type=x.device.type, dtype=self.amp_dtype, enabled=x.is_cuda):
            feats = self.model.get_intermediate_layers(x, n=self.layers, reshape=True, norm=True)
        return [f.float() for f in feats]
