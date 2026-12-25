"""蒸馏损失与掩码工具。所有 mask 均为 Patch 网格尺寸 [B, h, w]。"""
import torch
import torch.nn.functional as F

PAD_VALUE = 114 / 255  # Ultralytics letterbox / mosaic 的填充灰度


def valid_patch_mask(img: torch.Tensor, size: tuple[int, int], max_pad_ratio: float = 0.5) -> torch.Tensor:
    """填充像素占比 < max_pad_ratio 的 patch 视为有效。img: [B,3,H,W] in [0,1]."""
    pad = ((img - PAD_VALUE).abs().amax(1, keepdim=True) < 1.5 / 255).float()
    return F.adaptive_avg_pool2d(pad, size)[:, 0] < max_pad_ratio


def foreground_patch_mask(masks: torch.Tensor, batch_idx: torch.Tensor, bs: int, size: tuple[int, int],
                          overlap: bool, dilate: int = 1) -> torch.Tensor:
    """把 Ultralytics 的实例分割 GT 转成 patch 级前景, 并膨胀 dilate 个 patch。"""
    if overlap:  # [B, H/4, W/4], 值为实例序号
        fg = (masks > 0).float()
    else:  # [N, H/4, W/4] + batch_idx
        fg = torch.zeros((bs, *masks.shape[-2:]), device=masks.device)
        if masks.shape[0]:
            fg.index_add_(0, batch_idx.view(-1).long(), masks.float())
        fg = (fg > 0).float()
    fg = F.adaptive_max_pool2d(fg[:, None], size)
    if dilate > 0:
        fg = F.max_pool2d(fg, 2 * dilate + 1, stride=1, padding=dilate)
    return fg[:, 0] > 0


def cosine_kd_loss(student: torch.Tensor, teacher: torch.Tensor, valid: torch.Tensor,
                   fg: torch.Tensor | None = None, fg_weight: float = 0.0) -> torch.Tensor:
    """逐 patch 1-cos。fg_weight>0 时前景/背景分别求均值再加权, 避免细线被大面积地面淹没。"""
    d = 1.0 - F.cosine_similarity(student.float(), teacher.float(), dim=1)
    v = valid.float()
    if fg is None or fg_weight <= 0:
        return (d * v).sum() / v.sum().clamp(min=1.0)
    fgm = fg.float() * v
    bgm = (1.0 - fg.float()) * v
    l_bg = (d * bgm).sum() / bgm.sum().clamp(min=1.0)
    if fgm.sum() < 1:
        return l_bg
    l_fg = (d * fgm).sum() / fgm.sum()
    return fg_weight * l_fg + (1.0 - fg_weight) * l_bg


def gram_kd_loss(student: torch.Tensor, teacher: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Patch 间相似度矩阵对齐 (同 dinov3/loss/gram_loss.py 的 img_level+normalize+remove_neg 设定)。

    不需要通道对齐, 直接作用于学生原始特征; 无效 patch 置零后不贡献误差。
    """
    v = valid.flatten(1).unsqueeze(-1).float()
    s = F.normalize(student.float().flatten(2).transpose(1, 2), dim=-1) * v
    t = F.normalize(teacher.float().flatten(2).transpose(1, 2), dim=-1) * v
    gs = (s @ s.transpose(1, 2)).clamp(min=0)
    gt = (t @ t.transpose(1, 2)).clamp(min=0)
    return F.mse_loss(gs, gt)
