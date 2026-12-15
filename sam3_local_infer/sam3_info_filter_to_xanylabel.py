#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
按 SAM3 save_info 中的目标物字符串筛选样本，并导出为 X-AnyLabeling JSON。

输入约定：
1) 标注信息记录文件（save_info）：
   /path/to/xxx.txt:person,rug or carpet
   即：label_path:target1,target2,...

2) 原始图像路径文件（total_images_path_info.txt）：
   /path/to/xxx.jpg
   通过文件 stem 与 label 对应。

3) SAM3 YOLO-seg 标签目录（Sam3_auto_labels）：
   与图像同名的 .txt，内容为 YOLO Segmentation。

流程：
1. 读取 save_info，按行尾目标物字符串筛选。
2. 用 stem 在图像路径文件中找回原图。
3. 读取对应 YOLO-seg 标签，转换为 Labelme / X-AnyLabeling JSON。
4. 将图像与 JSON 保存到指定输出目录（默认复制图像）。
"""

from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

from PIL import Image
from tqdm import tqdm


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def load_image_path_index(image_info_file):
    """stem -> image_path"""
    index = {}
    dup = 0
    with Path(image_info_file).open("r", encoding="utf-8") as f:
        for line in f:
            image_path = line.strip()
            if not image_path:
                continue
            path = Path(image_path)
            stem = path.stem
            if stem in index:
                dup += 1
                continue
            index[stem] = path
    return index, dup


def parse_info_line(line):
    """
    解析：
      /abs/label.txt:person,rug or carpet
    """
    line = line.strip()
    if not line or ":" not in line:
        return None

    label_path_str, targets_str = line.split(":", 1)
    label_path = Path(label_path_str.strip())
    targets = [
        item.strip()
        for item in targets_str.split(",")
        if item.strip()
    ]
    if not targets:
        return None

    return {
        "label_path": label_path,
        "targets": targets,
        "stem": label_path.stem,
    }


def match_targets(sample_targets, filter_targets, match_mode):
    sample_set = set(sample_targets)
    filter_set = set(filter_targets)

    if match_mode == "all":
        return filter_set.issubset(sample_set)
    if match_mode == "exact":
        return sample_set == filter_set
    # default: any
    return bool(sample_set & filter_set)


def collect_filtered_samples(info_file, filter_targets, match_mode):
    selected = []
    total = 0
    with Path(info_file).open("r", encoding="utf-8") as f:
        for line in f:
            parsed = parse_info_line(line)
            if parsed is None:
                continue
            total += 1
            if not match_targets(parsed["targets"], filter_targets, match_mode):
                continue
            selected.append(parsed)
    return selected, total


def parse_yolo_seg_line(line):
    parts = line.strip().split()
    if len(parts) < 7:
        return None
    if (len(parts) - 1) % 2 != 0:
        return None

    try:
        class_id = int(float(parts[0]))
        coords = [float(v) for v in parts[1:]]
    except ValueError:
        return None

    points = []
    for idx in range(0, len(coords), 2):
        points.append((coords[idx], coords[idx + 1]))
    if len(points) < 3:
        return None
    return class_id, points


def resolve_label_name(class_id):
    if class_id in CLASS_ID_TO_LABEL:
        return CLASS_ID_TO_LABEL[class_id]
    if 0 <= class_id < len(CLASS_PROMPTS):
        prompt = CLASS_PROMPTS[class_id]
        return PROMPT_TO_LABEL.get(prompt, prompt)
    return f"class_{class_id}"


def allowed_class_ids_for_export(sample_targets):
    """
    决定 JSON 中保留哪些类别。

    - EXPORT_ONLY_FILTERED_CLASSES=True：
        仅保留“当前样本命中且属于 FILTER_TARGETS”的类别。
    - False：
        保留图像中全部 YOLO 实例。
    """
    if not EXPORT_ONLY_FILTERED_CLASSES:
        return None

    keep_prompts = set(sample_targets) & set(FILTER_TARGETS)
    keep_ids = set()
    for class_id, prompt in enumerate(CLASS_PROMPTS):
        if prompt in keep_prompts:
            keep_ids.add(class_id)
    return keep_ids


def yolo_txt_to_shapes(label_path, image_width, image_height, keep_class_ids=None):
    shapes = []
    if not Path(label_path).exists():
        return shapes

    text = Path(label_path).read_text(encoding="utf-8").strip()
    if not text:
        return shapes

    for line in text.splitlines():
        parsed = parse_yolo_seg_line(line)
        if parsed is None:
            continue

        class_id, norm_points = parsed
        if keep_class_ids is not None and class_id not in keep_class_ids:
            continue

        abs_points = []
        for x_norm, y_norm in norm_points:
            x = max(0.0, min(float(image_width), x_norm * image_width))
            y = max(0.0, min(float(image_height), y_norm * image_height))
            abs_points.append([x, y])

        if len(abs_points) < 3:
            continue

        shapes.append(
            {
                "label": resolve_label_name(class_id),
                "points": abs_points,
                "group_id": None,
                "description": None,
                "shape_type": "polygon",
                "flags": {},
                "mask": None,
            }
        )

    return shapes


def build_labelme_json(image_name, image_width, image_height, shapes):
    return {
        "version": LABELME_VERSION,
        "flags": {},
        "shapes": shapes,
        "imagePath": image_name,
        "imageData": None,
        "imageHeight": int(image_height),
        "imageWidth": int(image_width),
    }


def save_image(src_image, dst_image):
    dst_image.parent.mkdir(parents=True, exist_ok=True)
    if dst_image.exists() and not OVERWRITE:
        return "skip"

    if MOVE_IMAGES:
        if dst_image.exists():
            dst_image.unlink()
        shutil.move(str(src_image), str(dst_image))
    else:
        shutil.copy2(src_image, dst_image)
    return "ok"


def export_one(sample, image_path, output_dir):
    label_path = sample["label_path"]
    if not label_path.exists():
        # 兼容：info 中路径失效时，回退到 LABEL_DIR / stem.txt
        fallback = LABEL_DIR / f"{sample['stem']}.txt"
        if fallback.exists():
            label_path = fallback
        else:
            return {"status": "missing_label"}

    if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
        return {"status": "bad_image_ext"}

    dst_image = output_dir / image_path.name
    dst_json = output_dir / f"{image_path.stem}.json"

    image_status = save_image(image_path, dst_image)
    work_image = dst_image if dst_image.exists() else image_path

    with Image.open(work_image) as image:
        image_width, image_height = image.size

    keep_ids = allowed_class_ids_for_export(sample["targets"])
    shapes = yolo_txt_to_shapes(
        label_path=label_path,
        image_width=image_width,
        image_height=image_height,
        keep_class_ids=keep_ids,
    )

    if dst_json.exists() and not OVERWRITE:
        return {
            "status": "skip",
            "image_status": image_status,
            "shape_count": len(shapes),
        }

    payload = build_labelme_json(
        image_name=image_path.name,
        image_width=image_width,
        image_height=image_height,
        shapes=shapes,
    )
    with dst_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")

    return {
        "status": "ok",
        "image_status": image_status,
        "shape_count": len(shapes),
        "targets": sample["targets"],
    }


def main():
    info_file = Path(INFO_FILE).expanduser().resolve()
    image_info_file = Path(IMAGE_INFO_FILE).expanduser().resolve()
    label_dir = Path(LABEL_DIR).expanduser().resolve()
    output_dir = Path(OUTPUT_DIR).expanduser().resolve()

    if not info_file.is_file():
        raise FileNotFoundError(f"标注信息文件不存在：{info_file}")
    if not image_info_file.is_file():
        raise FileNotFoundError(f"图像路径文件不存在：{image_info_file}")
    if not label_dir.is_dir():
        raise FileNotFoundError(f"标签目录不存在：{label_dir}")
    if not FILTER_TARGETS:
        raise ValueError("FILTER_TARGETS 不能为空")
    if MATCH_MODE not in {"any", "all", "exact"}:
        raise ValueError("MATCH_MODE 仅支持 any / all / exact")

    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"info 文件：{info_file}")
    print(f"图像路径文件：{image_info_file}")
    print(f"标签目录：{label_dir}")
    print(f"输出目录：{output_dir}")
    print(f"筛选目标：{FILTER_TARGETS}")
    print(f"匹配模式：{MATCH_MODE}")
    print(f"仅导出筛选类别：{EXPORT_ONLY_FILTERED_CLASSES}")

    print("正在建立图像路径索引...")
    image_index, dup_stems = load_image_path_index(image_info_file)
    print(f"图像路径数：{len(image_index)}；重复 stem 跳过：{dup_stems}")

    print("正在按目标物筛选 save_info...")
    selected, total_info = collect_filtered_samples(
        info_file=info_file,
        filter_targets=FILTER_TARGETS,
        match_mode=MATCH_MODE,
    )
    print(f"info 总行数：{total_info}")
    print(f"筛选后样本：{len(selected)}")

    if MAX_EXPORT is not None and MAX_EXPORT >= 0:
        selected = selected[:MAX_EXPORT]
        print(f"按 MAX_EXPORT 截断后：{len(selected)}")

    if not selected:
        print("没有命中样本，结束。")
        return

    stats = Counter()
    failed_rows = []

    with tqdm(
        total=len(selected),
        desc="Export X-AnyLabeling",
        unit="img",
        dynamic_ncols=True,
    ) as progress_bar:
        for sample in selected:
            image_path = image_index.get(sample["stem"])
            if image_path is None:
                stats["missing_image"] += 1
                failed_rows.append(
                    {
                        "stem": sample["stem"],
                        "reason": "missing_image",
                        "label_path": str(sample["label_path"]),
                    }
                )
                progress_bar.update(1)
                continue

            if not image_path.exists():
                stats["image_not_found"] += 1
                failed_rows.append(
                    {
                        "stem": sample["stem"],
                        "reason": "image_not_found",
                        "image_path": str(image_path),
                    }
                )
                progress_bar.update(1)
                continue

            try:
                result = export_one(sample, image_path, output_dir)
                status = result["status"]
                stats[status] += 1
                if status == "ok":
                    if result["shape_count"] > 0:
                        stats["with_shapes"] += 1
                    else:
                        stats["empty_shapes"] += 1
                elif status not in {"skip"}:
                    failed_rows.append(
                        {
                            "stem": sample["stem"],
                            "reason": status,
                            "label_path": str(sample["label_path"]),
                        }
                    )
            except Exception as exc:
                stats["failed"] += 1
                failed_rows.append(
                    {
                        "stem": sample["stem"],
                        "reason": str(exc),
                        "label_path": str(sample["label_path"]),
                    }
                )
                tqdm.write(f"处理失败：{sample['stem']}；原因：{exc}")

            progress_bar.update(1)
            progress_bar.set_postfix(
                ok=stats["ok"],
                skip=stats["skip"],
                miss_img=stats["missing_image"] + stats["image_not_found"],
                failed=stats["failed"],
            )

    summary = {
        "info_file": str(info_file),
        "image_info_file": str(image_info_file),
        "label_dir": str(label_dir),
        "output_dir": str(output_dir),
        "filter_targets": FILTER_TARGETS,
        "match_mode": MATCH_MODE,
        "export_only_filtered_classes": EXPORT_ONLY_FILTERED_CLASSES,
        "class_prompts": CLASS_PROMPTS,
        "class_id_to_label": CLASS_ID_TO_LABEL,
        "prompt_to_label": PROMPT_TO_LABEL,
        "total_info": total_info,
        "selected": len(selected),
        "stats": dict(stats),
        "failed_count": len(failed_rows),
    }

    summary_path = output_dir / "export_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")

    if failed_rows:
        failed_path = output_dir / "export_failed.json"
        with failed_path.open("w", encoding="utf-8") as f:
            json.dump(failed_rows, f, ensure_ascii=False, indent=2)
            f.write("\n")

    print("\n========== 导出完成 ==========")
    print(f"筛选样本：{len(selected)}")
    print(f"成功：{stats['ok']}")
    print(f"跳过：{stats['skip']}")
    print(f"有标注：{stats['with_shapes']}")
    print(f"空标注：{stats['empty_shapes']}")
    print(f"缺图像：{stats['missing_image'] + stats['image_not_found']}")
    print(f"失败：{stats['failed']}")
    print(f"输出目录：{output_dir}")
    print(f"摘要：{summary_path}")


# ============================================================
# 配置：通常只需要修改这一部分
# ============================================================

BATCH_DIR = Path(
    "/data/database/aws_origin_sample/images/"
    "carpet_detection/date_20261201"
)

# 1) SAM3 标注信息记录文件
INFO_FILE = (
    BATCH_DIR
    / "total_person_rug or carpet_Cables or wires on the ground_"
    "Plastic sheets or plastic bags on the ground_"
    "Liquid stains on the ground_Sam3_auto_labels_save_info.txt"
)

# 2) 原始图像路径文件
IMAGE_INFO_FILE = BATCH_DIR / "total_images_path_info.txt"

# 3) YOLO-seg 标签目录
LABEL_DIR = BATCH_DIR / "Sam3_auto_labels"

# 输出目录
OUTPUT_DIR = BATCH_DIR / "xanylabel_filtered" / "wires_filtered_samples"

# # 需要筛选的目标物字符串（与 save_info 行尾一致）
# FILTER_TARGETS = [
#     "rug or carpet",
# ]
# 需要筛选的目标物字符串（与 save_info 行尾一致）
FILTER_TARGETS = [
    "Cables or wires on the ground",
]

# 匹配模式：
# - any   : 行尾目标包含 FILTER_TARGETS 中任意一个
# - all   : 行尾目标同时包含 FILTER_TARGETS 全部
# - exact : 行尾目标集合与 FILTER_TARGETS 完全一致
MATCH_MODE = "any"

# SAM3 训练/推理时的 Prompt 顺序，对应 YOLO class_id
CLASS_PROMPTS = [
    "person",
    "rug or carpet",
    "Cables or wires on the ground",
    "Plastic sheets or plastic bags on the ground",
    "Liquid stains on the ground",
]

# JSON 中显示的类别名（可自定义）
# 优先 CLASS_ID_TO_LABEL，其次 PROMPT_TO_LABEL，否则用原始 prompt
CLASS_ID_TO_LABEL = {
    # 0: "person",
    # 1: "carpet",
    # 2: "wire",
}
PROMPT_TO_LABEL = {
    "person": "person",
    "rug or carpet": "carpet",
    "Cables or wires on the ground": "wire",
    "Plastic sheets or plastic bags on the ground": "plastic",
    "Liquid stains on the ground": "liquid",
}

# True：JSON 只保留筛选目标对应类别；False：保留该图全部类别
EXPORT_ONLY_FILTERED_CLASSES = True

# True：移动图像；False：复制图像
MOVE_IMAGES = False

# 已存在文件是否覆盖
OVERWRITE = False

# Labelme / X-AnyLabeling version 字段
LABELME_VERSION = "5.5.0"

# 最多导出多少条；None 表示不限制
MAX_EXPORT = None


if __name__ == "__main__":
    main()
