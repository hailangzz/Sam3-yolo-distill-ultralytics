#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
阶段 3：SAM3 vs pt 比对，筛选 pt 模型的 hardcase 并导出（纯 CPU，秒级可重跑）

比对粒度：同一张图、同一个 pt 类别内，
把该类别映射到的全部 SAM3 Prompt 实例并集 与 pt 该类别实例并集 栅格化后比较。
一个 pt 类别可对应多个 Prompt；未映射的 Prompt 只做标注，不参与比对。
相比逐实例匹配，对“同一根电线被拆成多段 / 合并成一段”这类细长目标更稳健。

SAM3 迟滞阈值：
    >= SAM3_POS_CONF  才算 SAM3 确信有目标（判定 pt 漏检）
    >= SAM3_NEG_CONF  任何实例都算 SAM3 有候选（判定 pt 误检、计算 IoU）
    处于两者之间的灰区不会单独触发漏检。

hardcase 类型（HARDCASE_TYPES，靠前者为主类型）：
    pt_miss          SAM3 有、pt 无
    pt_false         pt 有、SAM3 无
    pt_partial_miss  都有但 IoU 低，且 pt 只覆盖了 SAM3 的一小部分
    pt_partial_false 都有但 IoU 低，且 pt 比 SAM3 多出大片区域
    pt_low_iou       都有但 IoU 低（其它情况）

输出（{OUTPUT_ROOT}/{batch}/）：
    hardcases/{type}/xxx.jpg + xxx.json      图像 + X-AnyLabeling JSON，可直接打开审核
    hardcase_manifest.csv                    每个 hardcase 一行，类型内按难度降序
    compare_details.csv                      每张图每个 Prompt 一行（含非 hardcase），便于调阈值
    compare_summary.json                     各类型 / 设备 / 预测桶 统计
"""

import csv
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import hc_config as cfg
import hc_common as hc


# ============================================================
# 类别映射
# ============================================================

def _normalize_prompts(value):
    """配置里既可以是 str，也可以是 list/tuple。"""
    if isinstance(value, (list, tuple)):
        items = value
    else:
        items = str(value).split("|")
    return [p.strip() for p in items if str(p).strip()]


def resolve_class_mapping(names):
    """
    返回 (class_map, prompt_to_class)。
    class_map: {pt_class_id: [prompt, ...]}
    prompt_to_class: {prompt: (class_id, class_name)}  一个 Prompt 只允许映射到一个 pt 类别
    """
    name_to_id = {name: cid for cid, name in names.items()}
    mapping = {}

    if cfg.PT_CLASS_TO_PROMPT:
        for key, raw in cfg.PT_CLASS_TO_PROMPT.items():
            if str(key) in name_to_id:
                class_id = name_to_id[str(key)]
            elif str(key).isdigit() and int(key) in names:
                class_id = int(key)
            else:
                raise ValueError(
                    f"PT_CLASS_TO_PROMPT 中的类别 {key!r} 不在 pt 模型类别里：{names}"
                )
            prompts = _normalize_prompts(raw)
            if not prompts:
                raise ValueError(f"类别 {key!r} 的 Prompt 列表为空")
            for prompt in prompts:
                if prompt not in cfg.TEXT_PROMPTS:
                    raise ValueError(
                        f"映射的 Prompt {prompt!r} 不在 TEXT_PROMPTS 中：{cfg.TEXT_PROMPTS}"
                    )
            mapping[class_id] = list(dict.fromkeys(prompts))
    elif len(names) == 1 and len(cfg.TEXT_PROMPTS) == 1:
        mapping[next(iter(names))] = [cfg.TEXT_PROMPTS[0]]
    else:
        raise ValueError(
            "必须用 --map 显式指定 pt 类别与 SAM3 Prompt 的对应关系"
            "（一个类别可对应多个 Prompt：--map wire=\"a|b\" 或重复 --map）。\n"
            f"pt 类别：{names}\n"
            f"TEXT_PROMPTS：{cfg.TEXT_PROMPTS}"
        )

    prompt_to_class = {}
    for class_id, prompts in mapping.items():
        class_name = names[class_id]
        for prompt in prompts:
            if prompt in prompt_to_class and prompt_to_class[prompt][0] != class_id:
                other = prompt_to_class[prompt][1]
                raise ValueError(
                    f"Prompt {prompt!r} 同时映射到了 pt 类别 {other!r} 和 {class_name!r}，"
                    f"一个 Prompt 只能对应一个 pt 类别。"
                )
            prompt_to_class[prompt] = (class_id, class_name)
    return mapping, prompt_to_class


def compared_prompts_of(class_map):
    """参与比对的 Prompt（按 TEXT_PROMPTS 顺序，去重）。"""
    seen = set()
    ordered = []
    for prompt in cfg.TEXT_PROMPTS:
        if any(prompt in prompts for prompts in class_map.values()) and prompt not in seen:
            ordered.append(prompt)
            seen.add(prompt)
    return ordered


# ============================================================
# 单图比对（按 pt 类别）
# ============================================================

def compare_class(class_id, class_name, prompts, sam_record, pt_record):
    width, height = sam_record["w"], sam_record["h"]
    canvas_w = cfg.COMPARE_CANVAS_WIDTH
    prompt_set = set(prompts)

    sam_all = [
        inst
        for inst in sam_record["inst"]
        if inst["p"] in prompt_set
        and inst["c"] >= cfg.SAM3_NEG_CONF
        and not hc.structure_filtered(inst["poly"], inst["p"], height)
    ]
    sam_pos = [inst for inst in sam_all if inst["c"] >= cfg.SAM3_POS_CONF]
    pt_all = [inst for inst in pt_record["inst"] if int(inst["id"]) == int(class_id)]
    pt_pos = [inst for inst in pt_all if inst["c"] >= cfg.PT_CONF_THRES]

    sam_mask = hc.rasterize([i["poly"] for i in sam_all], width, height, canvas_w)
    sam_pos_mask = hc.rasterize([i["poly"] for i in sam_pos], width, height, canvas_w)
    pt_mask = hc.rasterize(
        [p for p in (hc.inst_poly(i) for i in pt_pos) if p], width, height, canvas_w
    )

    canvas_area = float(sam_mask.size)
    min_area = cfg.MIN_AREA_RATIO * canvas_area
    sam_area = float(sam_mask.sum())
    pt_area = float(pt_mask.sum())

    sam_has = float(sam_pos_mask.sum()) >= min_area
    sam_any = sam_area >= min_area
    pt_has = pt_area >= min_area

    inter = float((sam_mask & pt_mask).sum())
    union = sam_area + pt_area - inter
    iou = inter / union if union > 0 else 0.0
    recall = inter / sam_area if sam_area > 0 else 0.0
    precision = inter / pt_area if pt_area > 0 else 0.0

    sam_max = max((i["c"] for i in sam_all), default=0.0)
    pt_max = max((i["c"] for i in pt_all), default=0.0)

    hard_type = ""
    score = 0.0
    if pt_has and sam_any:
        if iou < cfg.IOU_HARD:
            if recall < cfg.PARTIAL_RATIO <= precision:
                hard_type = "pt_partial_miss"
            elif precision < cfg.PARTIAL_RATIO <= recall:
                hard_type = "pt_partial_false"
            else:
                hard_type = "pt_low_iou"
            score = 1.0 - iou
    elif pt_has:
        hard_type = "pt_false"
        score = pt_max
    elif sam_has:
        hard_type = "pt_miss"
        score = sam_max

    if hard_type not in cfg.HARDCASE_TYPES:
        hard_type, score = "", 0.0

    return {
        "pt_class": class_name,
        "prompts": "|".join(prompts),
        "hard_type": hard_type,
        "score": round(score, 4),
        "sam_n": len(sam_all),
        "pt_n": len(pt_pos),
        "sam_max_conf": round(sam_max, 4),
        "pt_max_conf": round(pt_max, 4),
        "iou": round(iou, 4),
        "sam_area_ratio": round(sam_area / canvas_area, 5),
        "pt_area_ratio": round(pt_area / canvas_area, 5),
        "sam_recall": round(recall, 4),
        "pt_precision": round(precision, 4),
    }


def compare_sample(sam_record, pt_record, class_map, names):
    details = [
        compare_class(cid, names[cid], prompts, sam_record, pt_record)
        for cid, prompts in class_map.items()
    ]

    hard = [d for d in details if d["hard_type"]]
    primary = ""
    for hard_type in cfg.HARDCASE_TYPES:
        if any(d["hard_type"] == hard_type for d in hard):
            primary = hard_type
            break
    primary_detail = max(
        (d for d in hard if d["hard_type"] == primary),
        key=lambda d: d["score"],
        default=None,
    )
    return details, primary, primary_detail, hard


# ============================================================
# 导出
# ============================================================

def place_image(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if not cfg.OVERWRITE_EXPORT:
            return "skip"
        dst.unlink()

    if cfg.LINK_MODE == "hardlink":
        try:
            os.link(src, dst)
            return "ok"
        except OSError:
            pass  # 跨文件系统等情况退化为复制
    elif cfg.LINK_MODE == "symlink":
        os.symlink(src, dst)
        return "ok"

    shutil.copy2(src, dst)
    return "ok"


def build_shapes(sam_record, pt_record, class_map, prompt_to_class, names):
    """
    hardcase JSON 的 label 一律用 pt 类别名（已映射的 SAM3 / pt 实例）。
    JSON_SHAPES=both 时，pt 实例加 PT_LABEL_PREFIX，方便审核时区分来源。
    未映射但因 JSON_INCLUDE_ALL_PROMPTS 一并导出的 SAM3 实例，仍用 Prompt 兜底名。
    """
    shapes = []
    width, height = sam_record["w"], sam_record["h"]
    mapped_prompts = set(prompt_to_class)

    if cfg.JSON_SHAPES in ("sam3", "both"):
        wanted = set(cfg.TEXT_PROMPTS) if cfg.JSON_INCLUDE_ALL_PROMPTS else mapped_prompts
        for inst in sam_record["inst"]:
            if inst["p"] not in wanted or inst["c"] < cfg.SAM3_NEG_CONF:
                continue
            if hc.structure_filtered(inst["poly"], inst["p"], height):
                continue
            if inst["p"] in prompt_to_class:
                label = prompt_to_class[inst["p"]][1]
            else:
                label = hc.prompt_label(inst["p"])
            shapes.append(
                hc.make_shape(
                    label,
                    inst["poly"],
                    width,
                    height,
                    description=f"sam3 conf={inst['c']:.3f} prompt={inst['p']}",
                )
            )

    if cfg.JSON_SHAPES in ("pt", "both"):
        prefix = cfg.PT_LABEL_PREFIX if cfg.JSON_SHAPES == "both" else ""
        for inst in pt_record["inst"]:
            class_id = int(inst["id"])
            if class_id not in class_map or inst["c"] < cfg.PT_CONF_THRES:
                continue
            poly = hc.inst_poly(inst)
            if not poly:
                continue
            shapes.append(
                hc.make_shape(
                    prefix + names[class_id],
                    poly,
                    width,
                    height,
                    description=f"pt conf={inst['c']:.3f}",
                    rectangle=not inst.get("poly"),
                )
            )
    return shapes


def export_hardcase(
    sample, sam_record, pt_record, class_map, prompt_to_class, names, primary, output_dir, used_names
):
    name = sample["image_path"].name
    owner = used_names.get(name)
    if owner is not None and owner != sample["rel"]:
        name = f"{sample['device_sn']}_{sample['date']}_{name}"
    used_names[name] = sample["rel"]

    dst_dir = output_dir / "hardcases" / primary
    dst_image = dst_dir / name
    dst_json = dst_dir / (Path(name).stem + ".json")

    image_status = place_image(sample["image_path"], dst_image)

    if dst_json.exists() and not cfg.OVERWRITE_EXPORT:
        json_status = "skip"
    else:
        shapes = build_shapes(sam_record, pt_record, class_map, prompt_to_class, names)
        payload = hc.build_labelme_json(name, sam_record["w"], sam_record["h"], shapes)
        hc.write_json(dst_json, payload)
        json_status = "ok"

    return dst_image, dst_json, image_status, json_status


# ============================================================
# 主流程
# ============================================================

def write_csv(path, rows, fieldnames):
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    cfg.apply_cli()
    batch_date, image_dir, output_dir, sam3_dir = hc.resolve_batch_dirs()
    output_dir.mkdir(parents=True, exist_ok=True)

    sam_path = hc.sam3_cache_path(sam3_dir)
    pt_path = hc.pt_cache_path(output_dir)
    if not sam_path.exists():
        raise FileNotFoundError(
            f"缺少 SAM3 缓存，请先运行阶段 1：{sam_path}\n"
            f"SAM3 共享目录默认是 --out-dir 的父目录下的 sam3/，也可用 --sam3-dir 指定。"
        )
    if not pt_path.exists():
        raise FileNotFoundError(
            f"缺少 pt 缓存：{pt_path}\n"
            f"请先运行阶段 2。注意缓存文件名包含模型、缓存下限(c)和 imgsz(s)；"
            f"若本次 --pt-conf 比上次更低，缓存下限会随之降低，需要用同样的参数重跑阶段 2。"
        )

    sam_cache, sam_meta = hc.load_jsonl(sam_path)
    pt_cache, pt_meta = hc.load_jsonl(pt_path)
    hc.check_cache_source(sam_meta, image_dir, sam_path)
    hc.check_cache_source(pt_meta, image_dir, pt_path)
    if not pt_meta or "names" not in pt_meta:
        raise ValueError(f"pt 缓存缺少类别信息（_meta.names）：{pt_path}")

    names = {int(k): v for k, v in pt_meta["names"].items()}
    class_map, prompt_to_class = resolve_class_mapping(names)
    compared_prompts = compared_prompts_of(class_map)
    annotation_only = [p for p in cfg.TEXT_PROMPTS if p not in prompt_to_class]

    samples = hc.collect_samples(image_dir)
    print(f"[阶段3 比对] 批次：{batch_date}，样本：{len(samples)}")
    print(f"SAM3 共享目录：{sam3_dir}")
    print(f"任务输出目录：{output_dir}")
    print(f"pt 类别映射：{ {names[k]: v for k, v in class_map.items()} }")
    print(f"参与比对的 Prompt：{compared_prompts}")
    if annotation_only:
        print(f"仅标注、不比对的 Prompt：{annotation_only}")
    for line in cfg.describe():
        print(line)
    print(f"IoU 阈值：IOU_HARD={cfg.IOU_HARD}")

    stats = Counter()
    detail_rows = []
    hard_rows = []
    used_names = {}
    by_label = defaultdict(Counter)
    by_device = defaultdict(Counter)

    for sample in samples:
        rel = sample["rel"]
        sam_record = sam_cache.get(rel)
        pt_record = pt_cache.get(rel)
        if sam_record is None:
            stats["no_sam3_cache"] += 1
            continue
        if pt_record is None:
            stats["no_pt_cache"] += 1
            continue
        done = sam_record.get("done", {})
        if any(p not in done for p in compared_prompts):
            stats["sam3_prompt_not_done"] += 1
            continue
        # 缓存时的推理阈值若高于现在要求的候选阈值，缓存里缺少中间置信度的实例，结果不可靠
        if any(float(done[p]) > cfg.SAM3_NEG_CONF + 1e-9 for p in compared_prompts):
            stats["sam3_conf_cache_too_high"] += 1
            continue

        stats["compared"] += 1
        details, primary, primary_detail, hard = compare_sample(
            sam_record, pt_record, class_map, names
        )

        for detail in details:
            detail_rows.append(
                {
                    "rel_path": rel,
                    "device_sn": sample["device_sn"],
                    "device_label": sample["device_label"],
                    "device_conf": f"{sample['device_conf']:.3f}",
                    **detail,
                }
            )

        by_label[sample["device_label"]]["compared"] += 1
        by_device[sample["device_sn"]]["compared"] += 1
        if not primary:
            continue

        by_label[sample["device_label"]][primary] += 1
        by_device[sample["device_sn"]][primary] += 1
        stats[primary] += 1

        dst_image, dst_json, image_status, json_status = export_hardcase(
            sample,
            sam_record,
            pt_record,
            class_map,
            prompt_to_class,
            names,
            primary,
            output_dir,
            used_names,
        )
        hard_rows.append(
            {
                "primary_type": primary,
                "all_types": "|".join(sorted({d["hard_type"] for d in hard})),
                "score": primary_detail["score"],
                "pt_class": primary_detail["pt_class"],
                "prompts": primary_detail["prompts"],
                "sam_max_conf": primary_detail["sam_max_conf"],
                "pt_max_conf": primary_detail["pt_max_conf"],
                "iou": primary_detail["iou"],
                "sam_n": primary_detail["sam_n"],
                "pt_n": primary_detail["pt_n"],
                "device_sn": sample["device_sn"],
                "date": sample["date"],
                "device_label": sample["device_label"],
                "device_conf": f"{sample['device_conf']:.3f}",
                "rel_path": rel,
                "source_image": str(sample["image_path"]),
                "hardcase_image": str(dst_image),
                "hardcase_json": str(dst_json),
                "export_status": f"{image_status}/{json_status}",
            }
        )

    type_order = {t: i for i, t in enumerate(cfg.HARDCASE_TYPES)}
    hard_rows.sort(key=lambda r: (type_order[r["primary_type"]], -float(r["score"])))

    detail_fields = [
        "rel_path", "device_sn", "device_label", "device_conf", "pt_class", "prompts",
        "hard_type", "score", "sam_n", "pt_n", "sam_max_conf", "pt_max_conf", "iou",
        "sam_area_ratio", "pt_area_ratio", "sam_recall", "pt_precision",
    ]
    hard_fields = [
        "primary_type", "all_types", "score", "pt_class", "prompts",
        "sam_max_conf", "pt_max_conf", "iou", "sam_n", "pt_n",
        "device_sn", "date", "device_label", "device_conf",
        "rel_path", "source_image", "hardcase_image", "hardcase_json", "export_status",
    ]
    write_csv(output_dir / "compare_details.csv", detail_rows, detail_fields)
    write_csv(output_dir / "hardcase_manifest.csv", hard_rows, hard_fields)

    summary = {
        "batch_date": batch_date,
        "pt_model": pt_meta.get("model"),
        "pt_class_to_prompt": {names[k]: v for k, v in class_map.items()},
        "compared_prompts": compared_prompts,
        "annotation_only_prompts": annotation_only,
        "thresholds": {
            "pt_conf_thres": cfg.PT_CONF_THRES,
            "sam3_pos_conf": cfg.SAM3_POS_CONF,
            "sam3_neg_conf": cfg.SAM3_NEG_CONF,
            "iou_hard": cfg.IOU_HARD,
            "partial_ratio": cfg.PARTIAL_RATIO,
            "min_area_ratio": cfg.MIN_AREA_RATIO,
            "canvas_width": cfg.COMPARE_CANVAS_WIDTH,
        },
        "image_dir": str(image_dir),
        "sam3_dir": str(sam3_dir),
        "out_dir": str(output_dir),
        "text_prompts": cfg.TEXT_PROMPTS,
        "sam3_conf": cfg.SAM3_CONF,
        "samples": len(samples),
        "stats": dict(stats),
        "hardcase_total": len(hard_rows),
        "by_device_label": {k: dict(v) for k, v in by_label.items()},
        "by_device_sn": {k: dict(v) for k, v in by_device.items()},
    }
    hc.write_json(output_dir / "compare_summary.json", summary)

    print("\n========== 阶段3 完成 ==========")
    print(f"参与比对：{stats['compared']} / {len(samples)}")
    for key in ("no_sam3_cache", "no_pt_cache", "sam3_prompt_not_done", "sam3_conf_cache_too_high"):
        if stats[key]:
            print(f"  未比对（{key}）：{stats[key]}")
    if stats["sam3_conf_cache_too_high"]:
        print("  提示：这些图的 SAM3 缓存推理阈值高于当前候选阈值，请用更低的 --sam3-conf 重跑阶段 1。")
    print(f"Hardcase 总数：{len(hard_rows)}")
    for hard_type in cfg.HARDCASE_TYPES:
        print(f"  {hard_type}: {stats[hard_type]}")
    for label, counter in by_label.items():
        print(f"  [设备预测桶 {label}] {dict(counter)}")
    print(f"清单：{output_dir / 'hardcase_manifest.csv'}")
    print(f"样本集：{output_dir / 'hardcases'}")


if __name__ == "__main__":
    main()
