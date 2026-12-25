"""线材可分性探针: DINOv3 在 640 / 960 / 1280 输入下, 线缆 patch 与 地面/物体 patch 的可分性。

回答: 40x40 (stride16@640) 的教师特征能否表达 2-4px 细线?
指标: 以线缆骨架上若干 patch 为中心, 计算
  - cable_vs_floor : 线缆 patch 特征 与 地面参考 patch 平均特征 的 cos
  - cable_cohesion : 线缆 patch 之间的平均 cos (线缆自身是否成簇)
  - floor_cohesion : 地面 patch 之间平均 cos
  - 同时输出 线缆在该分辨率下的像素宽度(估计) 与 patch 大小的比值
"""
import sys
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
OUT = ROOT / "tools/out_dinov3_probe"
OUT.mkdir(parents=True, exist_ok=True)
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

# 坐标均为原图像素 (原图 1024x574). cable: 沿线缆的若干点; floor: 地面参考点
CASES = {
    "0.731": {
        "cable": [(735, 500), (790, 520), (830, 540), (905, 505), (960, 535), (985, 545)],
        "floor": [(300, 500), (450, 540), (620, 520), (850, 500)],
        "other": {"red_box": (470, 250), "wall": (700, 200), "socket": (975, 340)},
    },
    "0.867": {
        "cable": [(853, 310), (856, 370), (880, 405), (925, 400), (945, 440), (915, 455)],
        "floor": [(300, 520), (500, 500), (700, 540), (950, 500)],
        "other": {"robot_body": (690, 300), "wall": (420, 220), "socket": (840, 270)},
    },
}


def letterbox(img, size):
    h, w = img.shape[:2]
    r = size / max(h, w)
    nh, nw = round(h * r), round(w * r)
    top = ((size - nh) // 2) // 16 * 16
    left = ((size - nw) // 2) // 16 * 16
    canvas = np.full((size, size, 3), 114, np.uint8)
    canvas[top : top + nh, left : left + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return canvas, r, left, top


@torch.inference_mode()
def feats(model, bgr, size):
    lb, r, left, top = letterbox(bgr, size)
    x = torch.from_numpy(cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None].float().div(255)
    x = (x - MEAN) / STD
    f = model.get_intermediate_layers(x, n=1, reshape=True, norm=True)[0][0]
    return F.normalize(f.float(), dim=0), lb, r, left, top


def at(f, pt, r, left, top):
    g = size_to_grid = f.shape[-1]
    gx = min(max(int((pt[0] * r + left) / 16), 0), g - 1)
    gy = min(max(int((pt[1] * r + top) / 16), 0), g - 1)
    return gx, gy, f[:, gy, gx]


def main():
    model = dinov3_vitb16(pretrained=True, weights=str(WEIGHTS)).eval()
    sizes = [640, 960, 1280]
    for key, case in CASES.items():
        path = next(IMG_DIR.glob(f"*wire*{key}.jpg"))
        bgr = cv2.imread(str(path))
        print(f"\n== {path.name} {bgr.shape[1]}x{bgr.shape[0]}")
        rows = []
        for size in sizes:
            f, lb, r, left, top = feats(model, bgr, size)
            cab = [at(f, p, r, left, top) for p in case["cable"]]
            flo = [at(f, p, r, left, top) for p in case["floor"]]
            cab_cells = {(a, b) for a, b, _ in cab}
            cab_v = torch.stack([v for _, _, v in cab])
            flo_v = torch.stack([v for _, _, v in flo])
            flo_mean = F.normalize(flo_v.mean(0), dim=0)
            c_vs_f = float((cab_v @ flo_mean).mean())
            c_coh = float((cab_v @ cab_v.T).sum() - len(cab_v)) / max(len(cab_v) * (len(cab_v) - 1), 1)
            f_coh = float((flo_v @ flo_v.T).sum() - len(flo_v)) / max(len(flo_v) * (len(flo_v) - 1), 1)
            others = {k: float(at(f, p, r, left, top)[2] @ flo_mean) for k, p in case["other"].items()}
            wire_px = 3 * r  # 线缆在原图约 3px 宽 -> 该分辨率下
            print(f"[{size}] grid={f.shape[-1]}x{f.shape[-1]}  cable_vs_floor={c_vs_f:.3f}  "
                  f"cable_cohesion={c_coh:.3f}  floor_cohesion={f_coh:.3f}  "
                  f"unique_cable_cells={len(cab_cells)}/{len(cab)}  wire≈{wire_px:.1f}px ({wire_px/16:.2f} patch)  "
                  f"others_vs_floor={ {k: round(v, 3) for k, v in others.items()} }")

            # 可视化: 以第一个线缆点为查询的相似度图 (只画有效区)
            gx, gy, q = cab[len(cab) // 2]
            sim = torch.einsum("c,chw->hw", q, f).numpy()
            sim = np.clip(sim, 0, 1)
            hm = cv2.applyColorMap(cv2.resize((sim * 255).astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST),
                                   cv2.COLORMAP_JET)
            ov = cv2.addWeighted(lb, 0.45, hm, 0.55, 0)
            cv2.circle(ov, (gx * 16 + 8, gy * 16 + 8), max(size // 100, 5), (255, 255, 255), 2)
            ov = cv2.resize(ov[top : top + round(bgr.shape[0] * r)], (768, int(768 * bgr.shape[0] / bgr.shape[1])))
            cv2.putText(ov, f"cable-query sim @ input {size} (grid {f.shape[-1]})", (8, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            rows.append(ov)
        cv2.imwrite(str(OUT / f"wire_scale_{key}.jpg"), np.vstack(rows))
        print("[saved]", OUT / f"wire_scale_{key}.jpg")


if __name__ == "__main__":
    main()
