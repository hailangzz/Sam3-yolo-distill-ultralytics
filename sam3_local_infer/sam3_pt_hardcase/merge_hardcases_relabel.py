#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
将 hardcase 各类型子目录中的图像 + JSON 汇总到同一个文件夹，并把 JSON 里所有
shape 的 label 统一改成指定类别名（便于 X-AnyLabeling 审核 / 再训练）。

用法：
    python merge_hardcases_relabel.py \\
        --hardcase-dir /path/to/carpet_segment \\
        --label carpet

默认输出目录：{hardcase-dir}/xanylabel_{label}/
默认操作为移动（--copy 则复制，保留原 hardcases/）。
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
HARDCASE_TYPE_DIRS = {
    "pt_miss",
    "pt_false",
    "pt_partial_miss",
    "pt_partial_false",
    "pt_low_iou",
}


def resolve_hardcases_root(hardcase_dir: Path) -> Path:
    """接受任务目录（含 hardcases/）或直接传入 hardcases/。"""
    hardcase_dir = hardcase_dir.expanduser().resolve()
    if not hardcase_dir.is_dir():
        raise FileNotFoundError(f"路径不存在：{hardcase_dir}")
    if hardcase_dir.name == "hardcases":
        return hardcase_dir
    nested = hardcase_dir / "hardcases"
    if nested.is_dir():
        return nested
    # 若本身就是扁平目录（已有 jpg+json），也允许
    return hardcase_dir


def iter_hardcase_pairs(hardcases_root: Path):
    """
    产出 (image_path, json_path|None, type_name)。
    优先扫 hardcases/{type}/；若无类型子目录则扫 hardcases_root 自身。
    """
    type_dirs = [p for p in hardcases_root.iterdir() if p.is_dir() and p.name in HARDCASE_TYPE_DIRS]
    scan_dirs = [(d, d.name) for d in sorted(type_dirs)] if type_dirs else [(hardcases_root, "flat")]

    for folder, type_name in scan_dirs:
        images = sorted(
            p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        for image_path in images:
            json_path = folder / (image_path.name.rsplit(".", 1)[0] + ".json")
            if not json_path.is_file():
                json_path = None
            yield image_path, json_path, type_name

        # 孤立 JSON（没有对应图像）
        for json_path in sorted(folder.glob("*.json")):
            stem = json_path.name[:-5]  # 去掉 .json
            has_image = any((folder / f"{stem}{ext}").is_file() for ext in IMAGE_EXTS)
            if not has_image:
                yield None, json_path, type_name


def unique_dest_name(dst_dir: Path, name: str, used: set) -> str:
    if name not in used and not (dst_dir / name).exists():
        used.add(name)
        return name
    stem, suf = Path(name).stem, Path(name).suffix
    idx = 1
    while True:
        candidate = f"{stem}__{idx}{suf}"
        if candidate not in used and not (dst_dir / candidate).exists():
            used.add(candidate)
            return candidate
        idx += 1


def relabel_json(src_json: Path, dst_json: Path, label: str, image_name: str | None):
    with src_json.open("r", encoding="utf-8") as f:
        data = json.load(f)
    shapes = data.get("shapes") or []
    for shape in shapes:
        shape["label"] = label
    if image_name:
        data["imagePath"] = image_name
    data["imageData"] = None
    with dst_json.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


def transfer(src: Path, dst: Path, copy: bool):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if copy:
        shutil.copy2(src, dst)
    else:
        shutil.move(str(src), str(dst))


def main():
    parser = argparse.ArgumentParser(
        description="汇总 hardcase 图像+JSON 到同一文件夹，并统一 JSON label"
    )
    parser.add_argument(
        "--hardcase-dir",
        required=True,
        help="任务输出目录（含 hardcases/）或 hardcases 目录本身",
    )
    parser.add_argument(
        "--label",
        required=True,
        help='统一后的类别名，例如 carpet',
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="汇总输出目录（默认：{hardcase-dir}/xanylabel_{label}）",
    )
    parser.add_argument(
        "--copy",
        action="store_true",
        help="复制而不是移动（默认移动）",
    )
    args = parser.parse_args()

    label = args.label.strip()
    if not label:
        raise ValueError("--label 不能为空")

    hardcase_dir = Path(args.hardcase_dir).expanduser().resolve()
    hardcases_root = resolve_hardcases_root(hardcase_dir)

    if args.out_dir:
        out_dir = Path(args.out_dir).expanduser().resolve()
    else:
        base = hardcase_dir if hardcase_dir.name != "hardcases" else hardcase_dir.parent
        out_dir = (base / f"xanylabel_{label}").resolve()

    if out_dir.resolve() == hardcases_root.resolve():
        raise ValueError("--out-dir 不能与 hardcases 源目录相同")

    out_dir.mkdir(parents=True, exist_ok=True)

    stats = Counter()
    used_names: set[str] = set()
    orphan_json = 0
    missing_json = 0

    pairs = list(iter_hardcase_pairs(hardcases_root))
    if not pairs:
        print(f"未找到 hardcase 样本：{hardcases_root}")
        return

    print(f"源目录：{hardcases_root}")
    print(f"输出目录：{out_dir}")
    print(f"统一 label：{label}")
    print(f"模式：{'复制' if args.copy else '移动'}")
    print(f"待处理条目：{len(pairs)}")

    for image_path, json_path, type_name in pairs:
        stats[f"type_{type_name}"] += 1

        if image_path is None:
            # 孤立 JSON
            orphan_json += 1
            dst_json_name = unique_dest_name(out_dir, json_path.name, used_names)
            dst_json = out_dir / dst_json_name
            relabel_json(json_path, dst_json, label, image_name=None)
            if not args.copy:
                json_path.unlink()
            else:
                # relabel 已写到 dst；源保留
                pass
            stats["json"] += 1
            continue

        dst_image_name = unique_dest_name(out_dir, image_path.name, used_names)
        dst_image = out_dir / dst_image_name
        transfer(image_path, dst_image, args.copy)
        stats["image"] += 1

        if json_path is None:
            missing_json += 1
            continue

        dst_json = out_dir / (Path(dst_image_name).stem + ".json")
        # stem 含小数点时 Path.stem 会截断，改用文件名规则
        dst_json = out_dir / (dst_image_name.rsplit(".", 1)[0] + ".json")
        used_names.add(dst_json.name)
        relabel_json(json_path, dst_json, label, image_name=dst_image_name)
        if not args.copy:
            json_path.unlink(missing_ok=True)
        stats["json"] += 1

    print("\n========== 完成 ==========")
    print(f"图像：{stats['image']}，JSON：{stats['json']}")
    if missing_json:
        print(f"缺少 JSON 的图像：{missing_json}")
    if orphan_json:
        print(f"无对应图像的 JSON：{orphan_json}")
    for key in sorted(k for k in stats if k.startswith("type_")):
        print(f"  {key[5:]}: {stats[key]}")
    print(f"输出：{out_dir}")


if __name__ == "__main__":
    main()
