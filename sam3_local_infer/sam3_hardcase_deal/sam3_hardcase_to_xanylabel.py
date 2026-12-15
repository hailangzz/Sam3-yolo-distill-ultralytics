#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
将 SAM3 hardcase 样本导出为 X-AnyLabeling / Labelme 可用格式。

功能：
1. 在指定批次目录下创建 xanylabel_sam3 文件夹。
2. 收集 hardcases 中涉及的全部图像，剪切到 xanylabel_sam3。
3. 读取同名 SAM3 YOLO Segmentation 标注，转换为 Labelme JSON。
4. JSON 中的 label 可自定义。

输入示例：
  wire_detection_sam3_hardcases/date_20261201/hardcases/
    fp_exist_vs_sam3_empty/.../xxx.jpg
    fp_exist_vs_sam3_empty/.../xxx.txt

输出示例：
  wire_detection_sam3_hardcases/date_20261201/xanylabel_sam3/
    xxx.jpg
    xxx.json
"""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

from PIL import Image
from tqdm import tqdm


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def resolve_batch_dir():
    batch_date = str(BATCH_DATE).strip()
    batch_dir = (OUTPUT_ROOT / batch_date).expanduser().resolve()
    if not batch_dir.is_dir():
        raise FileNotFoundError(f"批次目录不存在：{batch_dir}")
    return batch_date, batch_dir


def collect_hardcase_images(hardcases_dir):
    images = []
    for path in hardcases_dir.rglob("*"):
        if not path.is_file():
            continue
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        images.append(path)
    return sorted(images)


def parse_yolo_seg_line(line):
    """
    解析 YOLO Segmentation 行：
      class_id x1 y1 x2 y2 ...
    坐标为归一化值 [0, 1]。
    """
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


def class_id_to_label(class_id):
    if CLASS_ID_TO_LABEL and class_id in CLASS_ID_TO_LABEL:
        return CLASS_ID_TO_LABEL[class_id]
    return DEFAULT_LABEL


def yolo_txt_to_shapes(label_path, image_width, image_height):
    shapes = []
    if label_path is None or not label_path.exists():
        return shapes

    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return shapes

    for line in text.splitlines():
        parsed = parse_yolo_seg_line(line)
        if parsed is None:
            continue

        class_id, norm_points = parsed
        abs_points = []
        for x_norm, y_norm in norm_points:
            x = max(0.0, min(float(image_width), x_norm * image_width))
            y = max(0.0, min(float(image_height), y_norm * image_height))
            abs_points.append([x, y])

        if len(abs_points) < 3:
            continue

        shapes.append(
            {
                "label": class_id_to_label(class_id),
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


def find_sam3_label_path(image_path):
    """
    优先使用 hardcase 旁同名 .txt（SAM3 标注）。
    忽略 *.device.txt。
    """
    candidate = image_path.with_suffix(".txt")
    if candidate.exists() and candidate.name.endswith(".device.txt"):
        return None
    if candidate.exists():
        return candidate
    return None


def export_one_image(image_path, export_dir):
    image_name = image_path.name
    dst_image = export_dir / image_name
    dst_json = export_dir / f"{image_path.stem}.json"
    src_label = find_sam3_label_path(image_path)

    if dst_image.exists() and not OVERWRITE:
        # 目标已有图像时，仍允许补写缺失 JSON
        pass
    else:
        if MOVE_IMAGES:
            shutil.move(str(image_path), str(dst_image))
        else:
            shutil.copy2(image_path, dst_image)

    work_image = dst_image if dst_image.exists() else image_path
    with Image.open(work_image) as image:
        image_width, image_height = image.size

    shapes = yolo_txt_to_shapes(
        label_path=src_label,
        image_width=image_width,
        image_height=image_height,
    )
    payload = build_labelme_json(
        image_name=image_name,
        image_width=image_width,
        image_height=image_height,
        shapes=shapes,
    )

    if dst_json.exists() and not OVERWRITE:
        return {
            "status": "skip",
            "image": dst_image.as_posix(),
            "json": dst_json.as_posix(),
            "shape_count": len(shapes),
        }

    with dst_json.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
        f.write("\n")

    return {
        "status": "ok",
        "image": dst_image.as_posix(),
        "json": dst_json.as_posix(),
        "shape_count": len(shapes),
        "src_label": src_label.as_posix() if src_label else "",
    }


def update_manifest_image_paths(batch_dir, export_dir):
    """
    可选：把 hardcase_manifest.csv 中已导出图像的 hardcase_image
    更新为 xanylabel_sam3 下的新路径，方便后续追踪。
    """
    if not UPDATE_MANIFEST:
        return None

    manifest_path = batch_dir / "hardcase_manifest.csv"
    if not manifest_path.exists():
        return None

    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
        if not rows:
            return None
        fieldnames = list(rows[0].keys())

    export_dir = export_dir.resolve()
    updated = 0
    for row in rows:
        hardcase_image = row.get("hardcase_image", "")
        if not hardcase_image:
            continue
        old_path = Path(hardcase_image)
        new_path = export_dir / old_path.name
        if new_path.exists():
            row["hardcase_image"] = new_path.as_posix()
            updated += 1

    tmp_path = manifest_path.with_suffix(".csv.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp_path.replace(manifest_path)
    return updated


def main():
    batch_date, batch_dir = resolve_batch_dir()
    hardcases_dir = batch_dir / "hardcases"
    export_dir = batch_dir / EXPORT_DIR_NAME

    if not hardcases_dir.is_dir():
        raise FileNotFoundError(f"hardcases 目录不存在：{hardcases_dir}")

    export_dir.mkdir(parents=True, exist_ok=True)
    images = collect_hardcase_images(hardcases_dir)

    print(f"批次目录：{batch_date}")
    print(f"hardcases：{hardcases_dir}")
    print(f"导出目录：{export_dir}")
    print(f"待处理图像：{len(images)}")
    print(f"默认 label：{DEFAULT_LABEL}")
    print(f"移动图像：{MOVE_IMAGES}")

    if not images:
        print("hardcases 中没有找到图像。")
        return

    ok_count = 0
    skip_count = 0
    failed_count = 0
    with_shape_count = 0
    empty_shape_count = 0

    with tqdm(
        total=len(images),
        desc="Export X-AnyLabeling",
        unit="img",
        dynamic_ncols=True,
    ) as progress_bar:
        for image_path in images:
            try:
                result = export_one_image(image_path, export_dir)
                if result["status"] == "skip":
                    skip_count += 1
                else:
                    ok_count += 1
                if result["shape_count"] > 0:
                    with_shape_count += 1
                else:
                    empty_shape_count += 1
            except Exception as exc:
                failed_count += 1
                tqdm.write(f"处理失败：{image_path}；原因：{exc}")

            progress_bar.update(1)
            progress_bar.set_postfix(
                ok=ok_count,
                skip=skip_count,
                failed=failed_count,
            )

    manifest_updated = update_manifest_image_paths(batch_dir, export_dir)

    summary = {
        "batch_date": batch_date,
        "hardcases_dir": str(hardcases_dir),
        "export_dir": str(export_dir),
        "total_images": len(images),
        "ok": ok_count,
        "skip": skip_count,
        "failed": failed_count,
        "with_shapes": with_shape_count,
        "empty_shapes": empty_shape_count,
        "default_label": DEFAULT_LABEL,
        "class_id_to_label": CLASS_ID_TO_LABEL,
        "move_images": MOVE_IMAGES,
        "manifest_updated": manifest_updated,
    }
    summary_path = export_dir / "export_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")

    print("\n========== 导出完成 ==========")
    print(f"成功：{ok_count}")
    print(f"跳过：{skip_count}")
    print(f"失败：{failed_count}")
    print(f"有标注 JSON：{with_shape_count}")
    print(f"空标注 JSON：{empty_shape_count}")
    if manifest_updated is not None:
        print(f"manifest 已更新路径数：{manifest_updated}")
    print(f"导出目录：{export_dir}")
    print(f"摘要：{summary_path}")


# ============================================================
# 配置：通常只需要修改这一部分
# ============================================================

OUTPUT_ROOT = Path(
    "/data/database/aws_origin_sample/images/"
    "wire_detection_sam3_hardcases"
)

# 当前批次
BATCH_DATE = "date_20261201"

# 导出子目录名
EXPORT_DIR_NAME = "xanylabel_sam3"

# JSON version 字段
LABELME_VERSION = "5.5.0"

# 自定义类别名：YOLO class_id -> label
# 未命中映射时使用 DEFAULT_LABEL
DEFAULT_LABEL = "wire"
CLASS_ID_TO_LABEL = {
    0: "wire",
}

# True：剪切图像到 xanylabel_sam3；False：仅复制
MOVE_IMAGES = True

# 目标文件已存在时是否覆盖 JSON / 重新移动
OVERWRITE = False

# 是否同步更新 hardcase_manifest.csv 中的 hardcase_image 路径
UPDATE_MANIFEST = True


if __name__ == "__main__":
    main()
