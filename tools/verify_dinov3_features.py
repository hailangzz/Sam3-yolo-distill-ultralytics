"""Step 0: DINOv3 ViT-B/16 特征探针。

验证项:
  1. 640x640 letterbox 输入下, Patch 特征形状 / dtype / 显存 / 耗时
  2. get_intermediate_layers 自动剔除 1 CLS + 4 Register token
  3. PCA 伪彩图 (前3主成分) —— 看反光/地面/线缆是否被分开
  4. 指定查询点的余弦相似度热力图 —— 看"反光点"与"普通地面"是否同簇
  5. 与 Ultralytics 预处理(RGB [0,1]) 的差异: 对比 有/无 ImageNet 归一化 的特征差异

用法:
  python tools/verify_dinov3_features.py
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "dinov3"))
from dinov3.hub.backbones import dinov3_vitb16  # noqa: E402

WEIGHTS = ROOT / "dinov3/weights/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth"
IMG_DIR = ROOT / "images_samples"
OUT_DIR = ROOT / "tools/out_dinov3_probe"
OUT_DIR.mkdir(parents=True, exist_ok=True)
IMGSZ = 640
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

# 每张图的查询点 (x, y) 基于原图 1280x720 坐标, 自行调整
QUERY_POINTS = {
    "0.702": {"reflect_tile": (500, 560), "plain_tile": (1000, 520), "wall_mural": (1100, 200)},
    "0.954": {"wood_floor": (700, 500), "floor_cable": (380, 395), "black_cloth": (80, 250)},
}


def letterbox(img_bgr, size=IMGSZ, color=114):
    h, w = img_bgr.shape[:2]
    r = size / max(h, w)
    nh, nw = round(h * r), round(w * r)
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top, left = ((size - nh) // 2) // 16 * 16, (size - nw) // 2  # top 对齐16, 保证patch网格一致
    canvas = np.full((size, size, 3), color, np.uint8)
    canvas[top : top + nh, left : left + nw] = resized
    return canvas, r, left, top


@torch.inference_mode()
def extract(model, x01, normalize=True, layers=(11,)):
    x = (x01 - MEAN.to(x01.device)) / STD.to(x01.device) if normalize else x01
    if x.is_cuda:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            feats = model.get_intermediate_layers(x, n=list(layers), reshape=True, norm=True)
    else:
        feats = model.get_intermediate_layers(x, n=list(layers), reshape=True, norm=True)
    return [f.float() for f in feats]


def pca_rgb(feat, valid=None, n=3):
    """feat: [C,H,W] -> [H,W,3] uint8. PCA 只在 valid(非padding) patch 上拟合"""
    c, h, w = feat.shape
    X = feat.reshape(c, -1).T
    v = torch.ones(h * w, dtype=torch.bool, device=X.device) if valid is None else valid.reshape(-1)
    mu = X[v].mean(0, keepdim=True)
    U, S, V = torch.pca_lowrank(X[v] - mu, q=n, center=False)
    P = (X - mu) @ V[:, :n]
    lo, hi = P[v].min(0).values, P[v].max(0).values
    P = ((P - lo) / (hi - lo + 1e-6)).clamp(0, 1)
    out = (P.reshape(h, w, n).cpu().numpy() * 255).astype(np.uint8)
    out[~v.reshape(h, w).cpu().numpy()] = 0
    return out


def heat(sim, size):
    sim = sim.cpu().numpy()
    sim = np.clip(sim, 0, 1)
    sim = cv2.resize((sim * 255).astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
    return cv2.applyColorMap(sim, cv2.COLORMAP_JET)


def main():
    assert WEIGHTS.is_file(), WEIGHTS
    dev = sys.argv[1] if len(sys.argv) > 1 else ("cuda" if torch.cuda.is_available() else "cpu")
    print("[device]", dev)
    model = dinov3_vitb16(pretrained=True, weights=str(WEIGHTS)).to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print(f"[model] n_storage_tokens={model.n_storage_tokens} embed_dim={model.embed_dim} "
          f"params={sum(p.numel() for p in model.parameters())/1e6:.1f}M")
    print(f"[tokens @640] 1 CLS + {model.n_storage_tokens} reg + {(IMGSZ//16)**2} patch = "
          f"{1 + model.n_storage_tokens + (IMGSZ//16)**2}")

    for path in sorted(IMG_DIR.glob("*.jpg")):
        key = path.stem.split("_")[-1]
        bgr = cv2.imread(str(path))
        lb, r, left, top = letterbox(bgr)
        rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
        x01 = torch.from_numpy(rgb).permute(2, 0, 1)[None].float().div(255).to(dev)

        cuda = dev.startswith("cuda")
        if cuda:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.time()
        f_last, f_mid = extract(model, x01, True, layers=(11, 5))
        if cuda:
            torch.cuda.synchronize()
        dt = (time.time() - t0) * 1000
        print(f"\n== {path.name}")
        print(f"[feat] last {tuple(f_last.shape)} {f_last.dtype}, mid {tuple(f_mid.shape)}; "
              f"time={dt:.1f}ms peak_mem={(torch.cuda.max_memory_allocated()/2**20 if cuda else 0):.0f}MiB")
        print(f"[feat stats] mean={f_last.mean():.3f} std={f_last.std():.3f} "
              f"per-patch L2 norm mean={f_last.norm(dim=1).mean():.2f}")

        # 有/无 ImageNet 归一化 差异
        valid = torch.zeros(40, 40, dtype=torch.bool, device=dev)
        valid[top // 16 : (top + int(round(bgr.shape[0] * r))) // 16, :] = True
        f_nonorm = extract(model, x01, False)[0]
        cosmap = F.cosine_similarity(f_last, f_nonorm, dim=1)[0]
        print(f"[norm ablation] 仅有效区: 跳过ImageNet归一化后与正确特征 cos = {cosmap[valid].mean():.3f}")

        # PCA
        print(f"[padding] 有效 patch 行 {int(valid.any(1).sum())}/40, 有效 patch 占比 {valid.float().mean():.1%}")
        pca_last = cv2.resize(pca_rgb(f_last[0], valid), (IMGSZ, IMGSZ), interpolation=cv2.INTER_NEAREST)
        pca_mid = cv2.resize(pca_rgb(f_mid[0], valid), (IMGSZ, IMGSZ), interpolation=cv2.INTER_NEAREST)

        # 矩形输入 640x384 (无padding) 与 letterbox 有效区域的一致性
        rect = cv2.resize(bgr, (640, 360), interpolation=cv2.INTER_LINEAR)
        rect = cv2.copyMakeBorder(rect, 16, 8, 0, 0, cv2.BORDER_CONSTANT, value=(114, 114, 114))  # 384
        xr = torch.from_numpy(cv2.cvtColor(rect, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].float().div(255).to(dev)
        fr = extract(model, xr, True)[0]
        r0 = top // 16
        a = f_last[0][:, r0 : r0 + 22]
        b = fr[0][:, 1:23]
        print(f"[rect 640x384] feat {tuple(fr.shape)}; 与 letterbox 640x640 有效区特征 cos = "
              f"{F.cosine_similarity(a, b, dim=0).mean():.3f}")

        # 相似度热力图
        panels = [lb, cv2.cvtColor(pca_last, cv2.COLOR_RGB2BGR), cv2.cvtColor(pca_mid, cv2.COLOR_RGB2BGR)]
        names = ["input(letterbox)", "PCA block11", "PCA block5"]
        fl = F.normalize(f_last[0], dim=0)
        pts = {}
        for name, (px, py) in QUERY_POINTS.get(key, {}).items():
            gx, gy = int((px * r + left) / 16), int((py * r + top) / 16)
            gx, gy = min(max(gx, 0), 39), min(max(gy, 0), 39)
            pts[name] = fl[:, gy, gx]
            sim = torch.einsum("c,chw->hw", fl[:, gy, gx], fl)
            hm = heat(sim, IMGSZ)
            overlay = cv2.addWeighted(lb, 0.45, hm, 0.55, 0)
            cv2.circle(overlay, (gx * 16 + 8, gy * 16 + 8), 7, (255, 255, 255), 2)
            cv2.putText(overlay, name, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            panels.append(overlay)
            names.append(f"sim:{name}")

        ks = list(pts)
        for i in range(len(ks)):
            for j in range(i + 1, len(ks)):
                print(f"[point cos] {ks[i]} vs {ks[j]} = {float(pts[ks[i]] @ pts[ks[j]]):.3f}")
        for p_, n_ in zip(panels, names):
            cv2.putText(p_, n_, (8, 620), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        # 排成两行
        half = (len(panels) + 1) // 2
        row1 = np.hstack(panels[:half])
        row2 = np.hstack(panels[half:] + [np.zeros_like(panels[0])] * (half - len(panels[half:])))
        out = OUT_DIR / f"probe_{key}.jpg"
        cv2.imwrite(str(out), np.vstack([row1, row2]))
        print(f"[saved] {out}")


if __name__ == "__main__":
    main()
