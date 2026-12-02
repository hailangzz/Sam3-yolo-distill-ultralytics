#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SAM3 vs 设备端 wire_detection 样本 Hardcase 挖掘

目录结构约定（设备端 AI 预测落盘）：
  wire_detection/
    date_YYYYMMDD/          # 批次日期父目录，便于数据管理
      {device_sn}/
        {YYYYMMDD}/         # 设备采集日期
          exist/            # 设备高置信正样本
          middle/           # 设备犹豫样本
          null/             # 设备负样本

  输出结构：
  wire_detection_sam3_hardcases/
    date_YYYYMMDD/
      hardcases/
      sam3_labels/
      hardcase_manifest.csv
      summary.json

  文件名：
    {timestamp}_{device_sn}_wire_detect_{exist|middle|null}_{conf}.jpg
    同名 .txt（若有）为设备端 YOLO Segmentation 标注，目前主要出现在 exist。

功能：
1. 复用可运行的本地 SAM3 推理流程，模型只加载一次。
2. 解析设备端样本的预测桶（exist/middle/null）与置信度。
3. 用 SAM3 文本 Prompt 推理，得到伪标注。
4. 按“设备预测 vs SAM3 预测”不一致规则筛选 hardcase。
5. 单独保存 hardcase 原图 + SAM3 标注，并输出清单。
"""

# 必须在 import torch 之前设置
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import gc
import csv
import json
import shutil
import contextlib
import io
import re
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm
from ultralytics.models.sam import SAM3SemanticPredictor


# SAM3 模型
MODEL_PATH = (
    "/data/Sam3-yolo-distill-ultralytics/"
    "Sam3-yolo-distill/models/sam3.pt"
)

# SAM3 BPE tokenizer
BPE_PATH = (
    "/data/Sam3-yolo-distill-ultralytics/"
    "Sam3-yolo-distill/models/"
    "bpe_simple_vocab_16e6.txt.gz"
)

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tif", ".tiff", ".webp",
}

MAX_OOM_RETRIES = 1

# 设备端文件名解析
DEVICE_FILENAME_RE = re.compile(
    r"^(?P<ts>\d+)_"
    r"(?P<device>[^_]+)_"
    r"(?P<task>[A-Za-z0-9_]+?)_"
    r"(?P<label>exist|middle|null)_"
    r"(?P<conf>\d+(?:\.\d+)?)"
    r"\.(?P<ext>[A-Za-z0-9]+)$",
    re.IGNORECASE,
)

VALID_DEVICE_LABELS = {"exist", "middle", "null"}

# 批次日期父目录：date_YYYYMMDD
BATCH_DATE_DIR_RE = re.compile(r"^date_\d{8}$", re.IGNORECASE)

# 对这些 Prompt，Mask 纵向中心落在图上半部分时过滤
FILTER_PROMPTS = {
    "rug or carpet",
    "Cables or wires on the ground",
    "Plastic sheets or plastic bags on the ground",
    "Liquid stains on the ground",
}


# ============================================================
# 静默输出 / CUDA
# ============================================================

@contextlib.contextmanager
def suppress_output():
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        with contextlib.redirect_stderr(stderr):
            yield


def cleanup_cuda_memory():
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        torch.cuda.empty_cache()


# ============================================================
# Predictor
# ============================================================

def create_predictor():
    if not Path(MODEL_PATH).is_file():
        raise FileNotFoundError(f"SAM3 模型文件不存在：{MODEL_PATH}")

    if not Path(BPE_PATH).is_file():
        raise FileNotFoundError(f"BPE tokenizer 文件不存在：{BPE_PATH}")

    overrides = {
        "conf": CONF,
        "task": "segment",
        "mode": "predict",
        "model": MODEL_PATH,
        "save": False,
    }

    with suppress_output():
        predictor = SAM3SemanticPredictor(overrides=overrides)
        predictor.bpe_path = BPE_PATH
        predictor.setup_model()

    return predictor


# ============================================================
# 样本解析
# ============================================================

def resolve_batch_dirs():
    """
    根据 BATCH_DATE 解析本批次输入/输出目录。

    - BATCH_DATE 形如 date_20261201
    - 输入：DATA_ROOT / BATCH_DATE
    - 输出：OUTPUT_ROOT / BATCH_DATE
    """
    batch_date = str(BATCH_DATE).strip()
    if not BATCH_DATE_DIR_RE.match(batch_date):
        raise ValueError(
            f"BATCH_DATE 格式不正确：{batch_date}，应为 date_YYYYMMDD"
        )

    image_dir = (DATA_ROOT / batch_date).expanduser().resolve()
    output_dir = (OUTPUT_ROOT / batch_date).expanduser().resolve()
    return batch_date, image_dir, output_dir


def parse_device_sample(image_path, root_dir):
    """
    解析设备端样本元信息。

    期望相对路径：
      {device_sn}/{YYYYMMDD}/{exist|middle|null}/{filename}

    优先用路径中的 exist/middle/null 目录，再用文件名中的 label/conf 兜底。
    """
    rel = image_path.relative_to(root_dir)
    parts = rel.parts

    path_label = ""
    label_idx = None
    for idx, part in enumerate(parts):
        if part.lower() in VALID_DEVICE_LABELS:
            path_label = part.lower()
            label_idx = idx
            break

    device_sn = ""
    date_str = ""
    if label_idx is not None and label_idx >= 2:
        device_sn = parts[label_idx - 2]
        date_str = parts[label_idx - 1]
    elif len(parts) >= 3:
        device_sn = parts[0]
        date_str = parts[1]
        path_label = parts[2].lower()

    match = DEVICE_FILENAME_RE.match(image_path.name)
    file_label = ""
    conf = None
    task = ""
    timestamp = ""

    if match:
        groups = match.groupdict()
        timestamp = groups["ts"]
        task = groups["task"]
        file_label = groups["label"].lower()
        conf = float(groups["conf"])
        if not device_sn:
            device_sn = groups["device"]

    device_label = path_label if path_label in VALID_DEVICE_LABELS else file_label
    if device_label not in VALID_DEVICE_LABELS:
        return None

    if conf is None:
        conf = 0.0

    return {
        "image_path": image_path,
        "rel_path": rel.as_posix(),
        "device_sn": device_sn,
        "date": date_str,
        "device_label": device_label,
        "device_conf": conf,
        "task": task or "wire_detect",
        "timestamp": timestamp,
        "device_label_path": image_path.with_suffix(".txt"),
    }


def collect_device_samples(image_dir, output_dir):
    """收集并解析设备端样本；可按桶过滤 / 限额。"""
    if not image_dir.exists():
        raise FileNotFoundError(f"输入图像文件夹不存在：{image_dir}")
    if not image_dir.is_dir():
        raise NotADirectoryError(f"输入路径不是文件夹：{image_dir}")

    output_root = output_dir.expanduser().resolve()
    exclude_dirs = {
        (output_root / "hardcases").resolve(),
        (output_root / "sam3_labels").resolve(),
    }

    samples_by_bucket = {name: [] for name in PROCESS_BUCKETS}

    for path in image_dir.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        resolved = path.resolve()
        skip = False
        for exclude_dir in exclude_dirs:
            try:
                resolved.relative_to(exclude_dir)
                skip = True
                break
            except ValueError:
                pass
        if skip:
            continue

        meta = parse_device_sample(path, image_dir)
        if meta is None:
            continue
        if meta["device_label"] not in samples_by_bucket:
            continue

        samples_by_bucket[meta["device_label"]].append(meta)

    selected = []
    for bucket in PROCESS_BUCKETS:
        bucket_samples = sorted(
            samples_by_bucket[bucket],
            key=lambda item: item["rel_path"],
        )
        limit = MAX_IMAGES_PER_BUCKET.get(bucket)
        if limit is not None and limit >= 0:
            bucket_samples = bucket_samples[:limit]
        selected.extend(bucket_samples)

    return selected


# ============================================================
# SAM3 -> YOLO
# ============================================================

def get_image_size(image_path, result=None):
    if result is not None:
        orig_shape = getattr(result, "orig_shape", None)
        if orig_shape is not None:
            height, width = orig_shape[:2]
            return int(width), int(height)

    with Image.open(image_path) as image:
        return image.size


def should_filter_target(polygon, class_id, image_height):
    if class_id < 0 or class_id >= len(TEXT_PROMPTS):
        return False

    prompt = TEXT_PROMPTS[class_id]
    if prompt not in FILTER_PROMPTS:
        return False
    if polygon is None or len(polygon) < 3:
        return False

    y_values = []
    for point in polygon:
        if point is None or len(point) < 2:
            continue
        y_values.append(float(point[1]))

    if not y_values:
        return False

    y_min = min(y_values)
    y_max = max(y_values)
    mask_y_center = (y_min + y_max) / 2.0
    return mask_y_center < image_height / 2.0


def masks_to_yolo_labels(result, image_width, image_height):
    labels = []

    if result is None:
        return labels

    masks = getattr(result, "masks", None)
    boxes = getattr(result, "boxes", None)
    if masks is None or boxes is None:
        return labels

    polygons = getattr(masks, "xy", None)
    classes = getattr(boxes, "cls", None)
    if polygons is None or classes is None:
        return labels

    try:
        class_ids = classes.cpu().numpy().astype(int)
    except Exception:
        class_ids = classes.numpy().astype(int)

    for polygon, class_id in zip(polygons, class_ids):
        if polygon is None or len(polygon) < 3:
            continue

        class_id = int(class_id)
        if should_filter_target(
            polygon=polygon,
            class_id=class_id,
            image_height=image_height,
        ):
            continue

        line = [str(class_id)]
        for point in polygon:
            x = float(point[0])
            y = float(point[1])
            x_norm = max(0.0, min(1.0, x / image_width))
            y_norm = max(0.0, min(1.0, y / image_height))
            line.append(f"{x_norm:.6f}")
            line.append(f"{y_norm:.6f}")
        labels.append(" ".join(line))

    return labels


def run_sam3_inference(predictor, image_path):
    with suppress_output():
        predictor.set_image(str(image_path))
        with torch.inference_mode():
            results = predictor(text=TEXT_PROMPTS)
    return results


def infer_sam3_labels(predictor, image_path):
    """
    返回：
      status: success / no_target / failed / cuda_oom
      labels: YOLO seg 行列表
      error: 可选错误信息
    """
    results = None
    try:
        results = run_sam3_inference(predictor, image_path)
        if results is None:
            results = []
        elif not isinstance(results, (list, tuple)):
            results = [results]

        all_labels = []
        for result in results:
            image_width, image_height = get_image_size(image_path, result)
            labels = masks_to_yolo_labels(
                result=result,
                image_width=image_width,
                image_height=image_height,
            )
            all_labels.extend(labels)

        del results
        results = None
        return {
            "status": "success" if all_labels else "no_target",
            "labels": all_labels,
            "error": None,
        }

    except torch.cuda.OutOfMemoryError:
        cleanup_cuda_memory()
        return {"status": "cuda_oom", "labels": [], "error": "cuda_oom"}

    except Exception as exc:
        return {"status": "failed", "labels": [], "error": str(exc)}

    finally:
        results = None
        gc.collect()


def infer_sam3_labels_with_retry(predictor, image_path):
    for attempt in range(MAX_OOM_RETRIES + 1):
        if attempt > 0:
            cleanup_cuda_memory()
        result = infer_sam3_labels(predictor, image_path)
        if result["status"] != "cuda_oom":
            return result
    return {"status": "failed", "labels": [], "error": "cuda_oom_retry_exhausted"}


# ============================================================
# Hardcase 判定与保存
# ============================================================

def classify_hardcase(device_label, sam3_has_target):
    """
    设备端预测 vs SAM3 不一致即视为 hardcase。

    - fp_exist_vs_sam3_empty:
        设备判 exist，SAM3 无目标 → 设备疑似误检
    - fn_null_vs_sam3_exist:
        设备判 null，SAM3 有目标 → 设备疑似漏检
    - middle_vs_sam3_exist:
        设备犹豫，SAM3 检出 → 优先关注的边界正样本
    - middle_vs_sam3_empty:
        设备犹豫，SAM3 无目标 → 边界负样本（可选）
    """
    if device_label == "exist" and not sam3_has_target:
        return "fp_exist_vs_sam3_empty"
    if device_label == "null" and sam3_has_target:
        return "fn_null_vs_sam3_exist"
    if device_label == "middle" and sam3_has_target:
        return "middle_vs_sam3_exist"
    if (
        device_label == "middle"
        and not sam3_has_target
        and SAVE_MIDDLE_SAM3_EMPTY
    ):
        return "middle_vs_sam3_empty"
    return None


def write_text_lines(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        if lines:
            f.write("\n".join(lines))
            f.write("\n")


def save_hardcase_bundle(meta, sam3_labels, hardcase_type, output_dir):
    """
    保存 hardcase：
      1) 复制原图
      2) 写 SAM3 标注
      3) 若存在设备端标注，额外复制一份 device_*.txt
    """
    rel = Path(meta["rel_path"])
    hardcase_img = (
        output_dir.expanduser()
        / "hardcases"
        / hardcase_type
        / rel
    )
    hardcase_sam3 = hardcase_img.with_suffix(".txt")
    hardcase_img.parent.mkdir(parents=True, exist_ok=True)

    if not hardcase_img.exists() or OVERWRITE_HARDCASE:
        shutil.copy2(meta["image_path"], hardcase_img)

    write_text_lines(hardcase_sam3, sam3_labels)

    device_label_src = meta["device_label_path"]
    device_label_dst = None
    if device_label_src.exists():
        device_label_dst = hardcase_img.with_name(
            f"{hardcase_img.stem}.device.txt"
        )
        if not device_label_dst.exists() or OVERWRITE_HARDCASE:
            shutil.copy2(device_label_src, device_label_dst)

    return {
        "hardcase_image": hardcase_img.as_posix(),
        "hardcase_sam3_label": hardcase_sam3.as_posix(),
        "hardcase_device_label": (
            device_label_dst.as_posix() if device_label_dst else ""
        ),
    }


def sam3_label_cache_path(meta, output_dir):
    return (
        output_dir.expanduser()
        / "sam3_labels"
        / Path(meta["rel_path"])
    ).with_suffix(".txt")


# ============================================================
# 主流程
# ============================================================

def main():
    batch_date, image_dir, output_dir = resolve_batch_dirs()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "hardcases").mkdir(parents=True, exist_ok=True)
    (output_dir / "sam3_labels").mkdir(parents=True, exist_ok=True)

    samples = collect_device_samples(image_dir, output_dir)
    total_count = len(samples)
    if total_count == 0:
        print(f"未找到可处理样本：{image_dir}")
        return

    bucket_counts = {}
    for sample in samples:
        bucket_counts[sample["device_label"]] = (
            bucket_counts.get(sample["device_label"], 0) + 1
        )

    print(f"批次目录：{batch_date}")
    print(f"输入目录：{image_dir}")
    print(f"输出目录：{output_dir}")
    print(f"待处理样本：{total_count}")
    print(f"桶分布：{bucket_counts}")
    print(f"TEXT_PROMPTS：{TEXT_PROMPTS}")
    print(f"SAM3 CONF：{CONF}")
    print("正在加载 SAM3 模型...")

    predictor = create_predictor()
    print("SAM3 模型加载完成，开始 hardcase 挖掘。")

    stats = {
        "success": 0,
        "no_target": 0,
        "hardcase": 0,
        "skip": 0,
        "failed": 0,
    }
    hardcase_type_counts = {}
    manifest_rows = []
    failed_rows = []

    manifest_path = output_dir / "hardcase_manifest.csv"
    failed_path = output_dir / "failed_samples.csv"
    summary_path = output_dir / "summary.json"

    with tqdm(
        total=total_count,
        desc="SAM3 Hardcase Mine",
        unit="img",
        dynamic_ncols=True,
    ) as progress_bar:
        for meta in samples:
            cache_path = sam3_label_cache_path(meta, output_dir)

            reused_cache = False
            if SKIP_EXISTING_SAM3_LABEL and cache_path.exists():
                with cache_path.open("r", encoding="utf-8") as f:
                    sam3_labels = [
                        line.strip()
                        for line in f
                        if line.strip()
                    ]
                infer_status = "success" if sam3_labels else "no_target"
                reused_cache = True
                stats["skip"] += 1
            else:
                infer = infer_sam3_labels_with_retry(
                    predictor=predictor,
                    image_path=meta["image_path"],
                )
                infer_status = infer["status"]
                sam3_labels = infer["labels"]

                if infer_status in {"success", "no_target"}:
                    write_text_lines(cache_path, sam3_labels)
                else:
                    stats["failed"] += 1
                    failed_rows.append(
                        {
                            "rel_path": meta["rel_path"],
                            "device_label": meta["device_label"],
                            "device_conf": meta["device_conf"],
                            "error": infer.get("error") or infer_status,
                        }
                    )
                    progress_bar.update(1)
                    progress_bar.set_postfix(
                        hardcase=stats["hardcase"],
                        skip=stats["skip"],
                        failed=stats["failed"],
                    )
                    continue

            if not reused_cache:
                if infer_status == "success":
                    stats["success"] += 1
                elif infer_status == "no_target":
                    stats["no_target"] += 1

            sam3_has_target = len(sam3_labels) > 0
            hardcase_type = classify_hardcase(
                device_label=meta["device_label"],
                sam3_has_target=sam3_has_target,
            )

            row = {
                "rel_path": meta["rel_path"],
                "device_sn": meta["device_sn"],
                "date": meta["date"],
                "device_label": meta["device_label"],
                "device_conf": f"{meta['device_conf']:.6f}",
                "sam3_has_target": int(sam3_has_target),
                "sam3_instance_count": len(sam3_labels),
                "hardcase_type": hardcase_type or "",
                "sam3_label_cache": cache_path.as_posix(),
                "hardcase_image": "",
                "hardcase_sam3_label": "",
                "hardcase_device_label": "",
            }

            if hardcase_type is not None:
                saved = save_hardcase_bundle(
                    meta=meta,
                    sam3_labels=sam3_labels,
                    hardcase_type=hardcase_type,
                    output_dir=output_dir,
                )
                row.update(saved)
                stats["hardcase"] += 1
                hardcase_type_counts[hardcase_type] = (
                    hardcase_type_counts.get(hardcase_type, 0) + 1
                )

            manifest_rows.append(row)
            progress_bar.update(1)
            progress_bar.set_postfix(
                hardcase=stats["hardcase"],
                skip=stats["skip"],
                failed=stats["failed"],
            )

    cleanup_cuda_memory()

    if manifest_rows:
        with manifest_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
            writer.writeheader()
            writer.writerows(manifest_rows)

    if failed_rows:
        with failed_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(failed_rows[0].keys()))
            writer.writeheader()
            writer.writerows(failed_rows)

    summary = {
        "batch_date": batch_date,
        "image_dir": str(image_dir),
        "output_dir": str(output_dir),
        "total": total_count,
        "bucket_counts": bucket_counts,
        "stats": stats,
        "hardcase_type_counts": hardcase_type_counts,
        "text_prompts": TEXT_PROMPTS,
        "conf": CONF,
        "process_buckets": PROCESS_BUCKETS,
        "max_images_per_bucket": MAX_IMAGES_PER_BUCKET,
    }
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n========== Hardcase 挖掘完成 ==========")
    print(f"批次目录：{batch_date}")
    print(f"样本总数：{total_count}")
    print(f"SAM3 有目标：{stats['success']}")
    print(f"SAM3 无目标：{stats['no_target']}")
    print(f"复用已有 SAM3 标注：{stats['skip']}")
    print(f"Hardcase 数：{stats['hardcase']}")
    print(f"Hardcase 类型分布：{hardcase_type_counts}")
    print(f"失败：{stats['failed']}")
    print(f"Hardcase 目录：{output_dir / 'hardcases'}")
    print(f"SAM3 标注缓存：{output_dir / 'sam3_labels'}")
    print(f"清单：{manifest_path}")
    print(f"摘要：{summary_path}")


# ============================================================
# 配置：通常只需要修改这一部分
# ============================================================

# 设备端 wire_detection 根目录（其下按 date_YYYYMMDD 分批）
DATA_ROOT = Path(
    "/data/database/aws_origin_sample/images/wire_detection"
)

# hardcase 输出根目录（其下同样按 date_YYYYMMDD 分批）
OUTPUT_ROOT = Path(
    "/data/database/aws_origin_sample/images/"
    "wire_detection_sam3_hardcases"
)

# 当前处理批次；切换新数据时只改这里
BATCH_DATE = "date_20261201"

# 文本 Prompt：类别 ID 按列表顺序从 0 开始
# TEXT_PROMPTS = [
#     "Cables or wires on the ground",
# ]

TEXT_PROMPTS = [
    "wires",
]

# SAM3 confidence
CONF = 0.40

# 处理哪些设备预测桶
PROCESS_BUCKETS = ["exist", "middle", "null"]

# 每桶最多处理多少张；None 表示不限制
# 注意：当前 null 约 3.6 万张，全量推理较慢，可先限额试跑
MAX_IMAGES_PER_BUCKET = {
    "exist": None,
    "middle": None,
    "null": 5000,  # 先限制 null；确认流程后可改成 None 全量
}

# 设备 middle + SAM3 无目标 是否也存为 hardcase
SAVE_MIDDLE_SAM3_EMPTY = False

# 已有 SAM3 标注缓存则跳过推理
SKIP_EXISTING_SAM3_LABEL = True

# 是否覆盖已导出的 hardcase 文件
OVERWRITE_HARDCASE = False


if __name__ == "__main__":
    main()
