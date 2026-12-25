"""DINOv3 -> YOLOv8-Seg 特征蒸馏训练器 (零侵入继承 Ultralytics SegmentationTrainer)。

设计约束:
  - 教师 / adapter 只挂在 trainer 上, 不进入 self.model, 因此不会被 ModelEMA 深拷贝, 也不会写进 best.pt;
    导出 ONNX / RKNN 的模型与原版 YOLOv8-Seg 完全一致。
  - hook 与 adapter 在 build_optimizer 中创建: 此时 EMA 已经构建完毕 (BaseTrainer._setup_train)。
  - adapter 参数并入同一个优化器, 跟随 warmup / LR scheduler。
"""
from __future__ import annotations

import math
from copy import copy
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.models.yolo.segment import SegmentationTrainer
from ultralytics.utils import DEFAULT_CFG, LOGGER
from ultralytics.utils.loss import v8SegmentationLoss
from ultralytics.utils.torch_utils import unwrap_model

from .losses import cosine_kd_loss, foreground_patch_mask, gram_kd_loss, valid_patch_mask
from .teacher import DINOv3Teacher

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DISTILL = dict(
    dinov3_repo=str(ROOT / "dinov3"),
    teacher_weights=str(ROOT / "dinov3/weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"),
    teacher_arch="vitb16",
    teacher_layer=11,  # ViT-B 最后一个 block
    student_layer=6,  # yolov8-seg.yaml: model[6] = Backbone P4 (stride 16)
    adapter_hidden=768,
    kd_lambda=1.0,  # 已按 batch_size 缩放, 与 YOLO 各项 loss 同量级
    kd_lambda_end=0.0,
    kd_decay_start=0.7,  # 训练进度 70% 之后余弦衰减到 kd_lambda_end
    fg_weight=0.6,  # 0 表示全图均匀 cosine
    fg_dilate=1,  # 前景膨胀 patch 数, 教师在线缆周围约 1 个 patch 都有响应
    gram_weight=0.0,  # >0 开启 Gram 关系蒸馏
)


class DistillSegCriterion:
    """训练用: YOLO 分割 loss + 蒸馏 loss, loss_items 追加 kd_loss (未乘 lambda 的原始值)。"""

    def __init__(self, trainer: "DinoV3DistillSegTrainer", base: v8SegmentationLoss):
        self.trainer = trainer
        self.base = base

    def __call__(self, preds, batch):
        loss, items = self.base(preds, batch)
        kd = self.trainer.compute_kd(batch)
        bs = batch["img"].shape[0]
        weighted = kd * self.trainer.kd_lambda_now() * bs
        return torch.cat([loss, weighted.view(1)]), torch.cat([items, kd.detach().view(1)])


class PadKDCriterion:
    """验证用: EMA 模型没有教师, 补一个 0 让 loss 向量长度与训练一致 (validator.py 用 zeros_like 初始化)。"""

    def __init__(self, base: v8SegmentationLoss):
        self.base = base

    def __call__(self, preds, batch):
        loss, items = self.base(preds, batch)
        return torch.cat([loss, loss.new_zeros(1)]), torch.cat([items, items.new_zeros(1)])


class DinoV3DistillSegTrainer(SegmentationTrainer):
    def __init__(self, cfg=DEFAULT_CFG, overrides: dict | None = None, _callbacks=None, distill: dict | None = None):
        unknown = set(distill or {}) - set(DEFAULT_DISTILL)
        if unknown:
            raise KeyError(f"未知的蒸馏参数: {sorted(unknown)}")
        self.distill = {**DEFAULT_DISTILL, **(distill or {})}
        self.teacher: DINOv3Teacher | None = None
        self.kd_adapter: nn.Module | None = None
        self._student_feat: torch.Tensor | None = None
        super().__init__(cfg, overrides, _callbacks)
        self.add_callback("on_model_save", lambda trainer: trainer._save_adapter())

    # ------------------------------------------------------------------ setup
    def get_validator(self):
        validator = super().get_validator()
        self.loss_names = (*self.loss_names, "kd_loss")
        return validator

    def build_optimizer(self, model, name="auto", lr=0.001, momentum=0.9, decay=1e-5, iterations=1e5):
        self._setup_distill(unwrap_model(model))
        holder = nn.ModuleDict({"model": unwrap_model(model), "kd_adapter": self.kd_adapter})
        return super().build_optimizer(holder, name, lr, momentum, decay, iterations)

    def _setup_distill(self, model: nn.Module):
        d = self.distill
        self.teacher = DINOv3Teacher(d["dinov3_repo"], d["teacher_weights"], d["teacher_arch"],
                                     layers=(d["teacher_layer"],)).to(self.device)
        layer = model.model[d["student_layer"]]
        c_s = self._probe_channels(model, layer)
        c_t, hid = self.teacher.embed_dim, d["adapter_hidden"]
        self.kd_adapter = nn.Sequential(
            nn.Conv2d(c_s, hid, 1, bias=False),
            nn.BatchNorm2d(hid),
            nn.GELU(),
            nn.Conv2d(hid, c_t, 1),
        ).to(self.device)
        self._load_adapter_for_resume()
        layer.register_forward_hook(self._capture_student)
        model.criterion = DistillSegCriterion(self, v8SegmentationLoss(model))
        LOGGER.info(
            f"DINOv3 distill: teacher dinov3_{d['teacher_arch']} block{d['teacher_layer']} ({c_t}d) <- "
            f"student model[{d['student_layer']}] ({c_s}d) via adapter; kd_lambda={d['kd_lambda']} "
            f"fg_weight={d['fg_weight']} gram_weight={d['gram_weight']}"
        )

    def _probe_channels(self, model: nn.Module, layer: nn.Module) -> int:
        out = {}

        def hook(module, inputs, output):
            out["c"] = output.shape[1]

        h = layer.register_forward_hook(hook)
        was_training = model.training
        model.eval()
        with torch.no_grad():
            model.predict(torch.zeros(1, self.data["channels"], 64, 64, device=self.device))
        model.train(was_training)
        h.remove()
        return out["c"]

    def _capture_student(self, module, inputs, output):
        if module.training:
            self._student_feat = output

    # ------------------------------------------------------------------ loss
    def kd_lambda_now(self) -> float:
        d = self.distill
        p = self.epoch / max(self.epochs - 1, 1)
        if p <= d["kd_decay_start"]:
            return d["kd_lambda"]
        r = min((p - d["kd_decay_start"]) / max(1.0 - d["kd_decay_start"], 1e-6), 1.0)
        return d["kd_lambda_end"] + (d["kd_lambda"] - d["kd_lambda_end"]) * 0.5 * (1 + math.cos(math.pi * r))

    def compute_kd(self, batch: dict) -> torch.Tensor:
        s = self._student_feat
        self._student_feat = None
        assert s is not None, "未捕获到学生特征, 检查 student_layer"
        img = batch["img"]
        t = self.teacher(img)[0]
        size = s.shape[-2:]
        if t.shape[-2:] != size:
            t = F.interpolate(t, size=size, mode="bilinear", align_corners=False)
        valid = valid_patch_mask(img, size)

        d = self.distill
        fg = None
        if d["fg_weight"] > 0 and "masks" in batch:
            fg = foreground_patch_mask(batch["masks"], batch["batch_idx"], img.shape[0], size,
                                       overlap=self.args.overlap_mask, dilate=d["fg_dilate"])
        loss = cosine_kd_loss(self.kd_adapter(s), t, valid, fg, d["fg_weight"])
        if d["gram_weight"] > 0:
            loss = loss + d["gram_weight"] * gram_kd_loss(s, t, valid)
        return loss

    # ------------------------------------------------------------------ loop overrides
    def _model_train(self):
        super()._model_train()
        if self.kd_adapter is not None:
            self.kd_adapter.train()

    def optimizer_step(self):
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=10.0)
        torch.nn.utils.clip_grad_norm_(self.kd_adapter.parameters(), max_norm=10.0)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad()
        if self.ema:
            self.ema.update(self.model)

    def validate(self):
        ema = self.ema.ema if self.ema else None
        if ema is not None:
            ema.criterion = PadKDCriterion(v8SegmentationLoss(ema))
        try:
            return super().validate()
        finally:
            if ema is not None:
                ema.criterion = None  # 不把自定义类写进 checkpoint

    # ------------------------------------------------------------------ adapter ckpt (仅用于 resume)
    @property
    def adapter_path(self) -> Path:
        return self.wdir / "kd_adapter_last.pt"

    def _save_adapter(self):
        if self.kd_adapter is not None:
            torch.save({"kd_adapter": self.kd_adapter.state_dict(), "distill": copy(self.distill),
                        "epoch": self.epoch}, self.adapter_path)

    def _load_adapter_for_resume(self):
        if self.args.resume and self.adapter_path.exists():
            ckpt = torch.load(self.adapter_path, map_location=self.device)
            self.kd_adapter.load_state_dict(ckpt["kd_adapter"])
            LOGGER.info(f"Resumed kd_adapter from {self.adapter_path} (epoch {ckpt['epoch']})")
