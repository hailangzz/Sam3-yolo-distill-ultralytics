#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
公共工具：样本发现、缓存读写、多边形/掩码、YOLO 与 X-AnyLabeling 格式转换。

注意：本模块不能 import ultralytics / torch（阶段 3 不需要 GPU，
阶段 2 还可能要使用另一份 ultralytics），重依赖放在各阶段内部。
"""

import contextlib
import hashlib
import io
import json
import re
from pathlib import Path

import cv2
import numpy as np

import hc_config as cfg


IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tif", ".tiff", ".webp",
}

VALID_DEVICE_LABELS = ("exist", "middle", "null")

BATCH_DATE_RE = re.compile(r"^date_\d{8}$", re.IGNORECASE)

# {timestamp}_{device_sn}_{task}_{exist|middle|null}_{conf}.jpg
DEVICE_FILENAME_RE = re.compile(
    r"^(?P<ts>\d+)_"
    r"(?P<device>[^_]+)_"
    r"(?P<task>[A-Za-z0-9_]+?)_"
    r"(?P<label>exist|middle|null)_"
    r"(?P<conf>\d+(?:\.\d+)?)"
    r"\.(?P<ext>[A-Za-z0-9]+)$",
    re.IGNORECASE,
)


# ============================================================
# 输出静默
# ============================================================

@contextlib.contextmanager
def suppress_output():
    """屏蔽 Ultralytics / SAM3 / 第三方库的普通 stdout、stderr。"""
    with contextlib.redirect_stdout(io.StringIO()):
        with contextlib.redirect_stderr(io.StringIO()):
            yield


# ============================================================
# 路径
# ============================================================

def resolve_batch_dirs():
    """
    返回 (批次名, 输入目录, 任务输出目录, SAM3 共享目录)。

    输入目录：--image-dir（IMAGE_DIR）优先，否则 DATA_ROOT/BATCH_DATE（须为 date_YYYYMMDD）。
    任务输出：--out-dir（OUT_DIR）优先，否则 OUTPUT_ROOT/{批次名}；放 pt 缓存与 hardcases。
    SAM3 目录：--sam3-dir 优先；否则 out_dir 的父目录下的 sam3/（多个 pt 任务共用一份 SAM3）。
    """
    if cfg.IMAGE_DIR:
        image_dir = Path(cfg.IMAGE_DIR).expanduser().resolve()
        batch_name = image_dir.name
    else:
        batch_name = str(cfg.BATCH_DATE).strip()
        if not BATCH_DATE_RE.match(batch_name):
            raise ValueError(f"BATCH_DATE 格式不正确：{batch_name}，应为 date_YYYYMMDD")
        image_dir = (Path(cfg.DATA_ROOT) / batch_name).expanduser().resolve()

    if not image_dir.is_dir():
        raise FileNotFoundError(f"输入图像文件夹不存在：{image_dir}")

    if cfg.OUT_DIR:
        output_dir = Path(cfg.OUT_DIR).expanduser().resolve()
    else:
        output_dir = (Path(cfg.OUTPUT_ROOT) / batch_name).expanduser().resolve()

    if cfg.SAM3_DIR:
        sam3_dir = Path(cfg.SAM3_DIR).expanduser().resolve()
    else:
        sam3_dir = (output_dir.parent / "sam3").resolve()

    return batch_name, image_dir, output_dir, sam3_dir


def check_cache_source(meta, image_dir, cache_path):
    """
    缓存按相对路径索引。若目录曾用于另一个图像文件夹（例如两个文件夹同名），
    相对路径可能碰巧相同，导致静默用错缓存，这里直接报错。
    """
    cached = (meta or {}).get("image_dir")
    if cached and Path(cached) != Path(image_dir):
        raise RuntimeError(
            f"缓存来源与当前输入不一致，已中止以免结果混淆：\n"
            f"  缓存：{cache_path}\n"
            f"  缓存时的图像目录：{cached}\n"
            f"  当前图像目录：{image_dir}\n"
            f"请换 --sam3-dir / --out-dir，或确认 --image-dir 与缓存一致。"
        )


# ============================================================
# 样本发现
# ============================================================

def parse_device_sample(image_path, image_dir):
    """
    解析设备端样本元信息。
    相对路径形如 {device_sn}/{YYYYMMDD}/{exist|middle|null}/{filename}。
    """
    rel = image_path.relative_to(image_dir)
    parts = rel.parts

    path_label = ""
    label_idx = None
    for idx, part in enumerate(parts[:-1]):
        if part.lower() in VALID_DEVICE_LABELS:
            path_label = part.lower()
            label_idx = idx
            break

    device_sn = ""
    date_str = ""
    if label_idx is not None and label_idx >= 1:
        date_str = parts[label_idx - 1]
    if label_idx is not None and label_idx >= 2:
        device_sn = parts[label_idx - 2]

    match = DEVICE_FILENAME_RE.match(image_path.name)
    file_label = ""
    conf = 0.0
    timestamp = ""
    if match:
        groups = match.groupdict()
        timestamp = groups["ts"]
        file_label = groups["label"].lower()
        conf = float(groups["conf"])
        if not device_sn:
            device_sn = groups["device"]

    device_label = path_label if path_label in VALID_DEVICE_LABELS else file_label
    if device_label not in VALID_DEVICE_LABELS:
        # 不符合设备端命名/目录结构的图像：仍然处理，归入 unknown 桶
        device_label = "unknown"
        conf = 0.0

    return {
        "image_path": image_path,
        "rel": rel.as_posix(),
        "device_sn": device_sn,
        "date": date_str,
        "device_label": device_label,
        "device_conf": conf,
        "timestamp": timestamp,
    }


def _pick_evenly(items, limit):
    """均匀抽样，避免只取到排序靠前的单个设备。"""
    if limit is None or limit < 0 or limit >= len(items):
        return items
    if limit == 0:
        return []
    step = len(items) / float(limit)
    return [items[int(i * step)] for i in range(limit)]


def collect_samples(image_dir):
    """收集批次目录下的设备端样本，按桶限额，返回有序列表。"""
    by_bucket = {name: [] for name in cfg.PROCESS_BUCKETS}

    for path in image_dir.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        meta = parse_device_sample(path, image_dir)
        if meta is None or meta["device_label"] not in by_bucket:
            continue
        by_bucket[meta["device_label"]].append(meta)

    selected = []
    for bucket in cfg.PROCESS_BUCKETS:
        items = sorted(by_bucket[bucket], key=lambda item: item["rel"])
        if cfg.LIMIT_PER_BUCKET is not None:
            limit = cfg.LIMIT_PER_BUCKET
        else:
            limit = cfg.MAX_IMAGES_PER_BUCKET.get(bucket)
        selected.extend(_pick_evenly(items, limit))
    return selected


# ============================================================
# JSONL 缓存（追加写，断点续跑；同一 rel 以后写入者为准）
# ============================================================

def load_jsonl(path):
    """返回 (records_by_rel, meta)。容忍中断导致的半行。"""
    records = {}
    meta = None
    path = Path(path)
    if not path.exists():
        return records, meta

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "_meta" in obj:
                meta = obj["_meta"]
                continue
            if "rel" in obj:
                records[obj["rel"]] = obj
    return records, meta


class JsonlAppender:
    """追加写 JSONL，每条记录立即 flush，异常中断不丢已完成部分。"""

    def __init__(self, path, meta=None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        is_new = not self.path.exists() or self.path.stat().st_size == 0
        self._fh = self.path.open("a", encoding="utf-8")
        if is_new and meta is not None:
            self.write({"_meta": meta})

    def write(self, obj):
        self._fh.write(json.dumps(obj, ensure_ascii=False, separators=(",", ":")))
        self._fh.write("\n")
        self._fh.flush()

    def close(self):
        self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def model_signature(model_path):
    """用路径 + 大小 + 修改时间生成短签名，模型一变缓存自动失效。"""
    path = Path(model_path).expanduser().resolve()
    stat = path.stat()
    raw = f"{path}|{stat.st_size}|{stat.st_mtime_ns}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:8]


def sam3_cache_path(output_dir):
    return output_dir / "sam3_predictions.jsonl"


def pt_cache_path(output_dir):
    if not cfg.PT_MODEL_PATH:
        raise ValueError("未设置 PT_MODEL_PATH（hc_config.py 或 --pt-model）")
    model_path = Path(cfg.PT_MODEL_PATH).expanduser().resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"pt 模型不存在：{model_path}")
    tag = (
        f"{model_path.stem}_{model_signature(model_path)}"
        f"_c{cfg.PT_CACHE_CONF:g}_s{cfg.PT_IMGSZ}"
    )
    return output_dir / f"pt_predictions_{tag}.jsonl"


# ============================================================
# 多边形 / 掩码
# ============================================================

def round_poly(points):
    """float 多边形 -> 保留 1 位小数的 list，减小缓存体积。"""
    return [[round(float(x), 1), round(float(y), 1)] for x, y in points]


def box_to_poly(box):
    x1, y1, x2, y2 = box
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def inst_poly(inst):
    """实例多边形；仅有框（检测模型）时用矩形代替。"""
    poly = inst.get("poly")
    if poly and len(poly) >= 3:
        return poly
    box = inst.get("box")
    if box:
        return box_to_poly(box)
    return None


def structure_filtered(poly, prompt, image_height):
    """上半部分结构过滤：True 表示该目标应被丢弃。"""
    if not cfg.APPLY_STRUCTURE_FILTER or prompt not in cfg.FILTER_PROMPTS:
        return False
    if not poly or len(poly) < 3:
        return False
    ys = [float(p[1]) for p in poly]
    return (min(ys) + max(ys)) / 2.0 < image_height / 2.0


def rasterize(polys, width, height, canvas_width):
    """把一组多边形栅格化到统一画布，返回 uint8 掩码（并集）。"""
    scale = canvas_width / float(width)
    canvas_h = max(1, int(round(height * scale)))
    mask = np.zeros((canvas_h, canvas_width), dtype=np.uint8)
    for poly in polys:
        if not poly or len(poly) < 3:
            continue
        pts = np.round(np.asarray(poly, dtype=np.float32) * scale).astype(np.int32)
        cv2.fillPoly(mask, [pts], 1)
    return mask


# ============================================================
# 格式转换
# ============================================================

def poly_to_yolo_line(class_id, poly, width, height):
    parts = [str(int(class_id))]
    for x, y in poly:
        parts.append(f"{max(0.0, min(1.0, x / width)):.6f}")
        parts.append(f"{max(0.0, min(1.0, y / height)):.6f}")
    return " ".join(parts)


def make_shape(label, poly, width, height, description=None, rectangle=False):
    """构造 Labelme / X-AnyLabeling shape。坐标裁剪到图像范围。"""
    pts = [
        [max(0.0, min(float(width), float(x))), max(0.0, min(float(height), float(y)))]
        for x, y in poly
    ]
    if rectangle:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        pts = [[min(xs), min(ys)], [max(xs), max(ys)]]
    return {
        "label": label,
        "points": pts,
        "group_id": None,
        "description": description,
        "shape_type": "rectangle" if rectangle else "polygon",
        "flags": {},
        "mask": None,
    }


def build_labelme_json(image_name, width, height, shapes):
    return {
        "version": cfg.LABELME_VERSION,
        "flags": {},
        "shapes": shapes,
        "imagePath": image_name,
        "imageData": None,
        "imageHeight": int(height),
        "imageWidth": int(width),
    }


def prompt_label(prompt):
    return cfg.PROMPT_TO_LABEL.get(prompt, prompt)


# ============================================================
# 杂项
# ============================================================

def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_json(path, obj):
    write_text(path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
