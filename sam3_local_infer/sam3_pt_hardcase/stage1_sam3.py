#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
阶段 1：SAM3 一次推理获取 TEXT_PROMPTS 中全部目标

- 每张图只做一次 set_image，一次 predictor(text=全部待跑 Prompt)。
- 结果写入共享的 --sam3-dir（默认：--out-dir 父目录/sam3/），多个 pt 任务可复用。
- 按“图像 + Prompt”缓存到 sam3_predictions.jsonl（原始多边形 + 置信度）：
    * 断点续跑：已完成的图像/Prompt 自动跳过；
    * 以后新增 Prompt，只补跑新增的 Prompt；
    * 调低 SAM3_CONF 时，只重跑受影响的 Prompt；
    * 结构过滤、置信度阈值都在读取缓存后应用，改阈值不需要重新推理。
- 结束后由缓存派生（可随时重新生成）：
    sam3_labels/{rel}.txt          YOLO-seg 标签（class_id = TEXT_PROMPTS 下标）
    sam3_target_info.txt           每行  标签绝对路径:目标1,目标2   （同 sam3_predict.py）
    total_images_path_info.txt     已处理图像绝对路径
    sam3_prompt_stats.json         各 Prompt 检出统计（按设备预测桶）
"""

# 必须在 import torch 之前设置
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import hc_config as cfg

# 必须先于 ultralytics 导入：保证使用本项目的 ultralytics（含 SAM3SemanticPredictor），
# 而不是 site-packages 里的版本。
sys.path.insert(0, str(cfg.PROJECT_ROOT))

import gc
from collections import Counter, defaultdict

import torch
from PIL import Image
from tqdm import tqdm

import hc_common as hc


def cleanup_cuda_memory():
    gc.collect()
    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        torch.cuda.empty_cache()


def create_predictor():
    from ultralytics.models.sam import SAM3SemanticPredictor

    if not Path(cfg.SAM3_MODEL_PATH).is_file():
        raise FileNotFoundError(f"SAM3 模型文件不存在：{cfg.SAM3_MODEL_PATH}")
    if not Path(cfg.SAM3_BPE_PATH).is_file():
        raise FileNotFoundError(f"BPE tokenizer 文件不存在：{cfg.SAM3_BPE_PATH}")

    overrides = {
        "conf": cfg.SAM3_CONF,
        "task": "segment",
        "mode": "predict",
        "model": cfg.SAM3_MODEL_PATH,
        "save": False,
        # 关闭逐图日志；SAM3 实际使用 644（须为 stride 14 的倍数），显式写出以免每张图报警告
        "verbose": False,
        "imgsz": 644,
    }
    with hc.suppress_output():
        predictor = SAM3SemanticPredictor(overrides=overrides)
        predictor.bpe_path = cfg.SAM3_BPE_PATH
        predictor.setup_model()
    return predictor


def prompts_to_run(record, prompts, conf):
    """该图还需要跑哪些 Prompt（没跑过，或之前的置信度下限比现在高）。"""
    done = (record or {}).get("done", {})
    missing = []
    for prompt in prompts:
        used_conf = done.get(prompt)
        if used_conf is None or conf < float(used_conf) - 1e-9:
            missing.append(prompt)
    return missing


def infer_prompts(predictor, image_path, prompts):
    """对单张图跑指定 Prompt，返回 (width, height, instances)。"""
    with hc.suppress_output():
        predictor.set_image(str(image_path))
        with torch.inference_mode():
            results = predictor(text=prompts)

    if results is None:
        results = []
    elif not isinstance(results, (list, tuple)):
        results = [results]

    width = height = None
    instances = []

    for result in results:
        orig_shape = getattr(result, "orig_shape", None)
        if orig_shape is not None:
            height, width = int(orig_shape[0]), int(orig_shape[1])

        masks = getattr(result, "masks", None)
        boxes = getattr(result, "boxes", None)
        if masks is None or boxes is None:
            continue
        polygons = getattr(masks, "xy", None)
        if polygons is None or getattr(boxes, "cls", None) is None:
            continue

        class_ids = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()

        for polygon, class_id, conf in zip(polygons, class_ids, confs):
            if polygon is None or len(polygon) < 3:
                continue
            if not 0 <= int(class_id) < len(prompts):
                continue
            instances.append(
                {
                    "p": prompts[int(class_id)],
                    "c": round(float(conf), 4),
                    "poly": hc.round_poly(polygon),
                }
            )

    if width is None:
        with Image.open(image_path) as image:
            width, height = image.size

    del results
    return width, height, instances


def infer_with_retry(predictor, image_path, prompts):
    """
    CUDA OOM 时清理显存并重试；仍 OOM 且有多个 Prompt 时，把 Prompt 拆成两半分别推理再合并
    （显存随 Prompt 数增长，拆开后峰值更低）。返回 (status, payload)。
    """
    last_error = None
    for attempt in range(cfg.MAX_OOM_RETRIES + 1):
        if attempt > 0:
            cleanup_cuda_memory()
        try:
            return "ok", infer_prompts(predictor, image_path, prompts)
        except torch.cuda.OutOfMemoryError:
            cleanup_cuda_memory()
            last_error = "cuda_oom"
        except Exception as exc:
            return "failed", str(exc)
        finally:
            gc.collect()

    if last_error == "cuda_oom" and len(prompts) > 1:
        mid = len(prompts) // 2
        width = height = None
        instances = []
        for part in (prompts[:mid], prompts[mid:]):
            status, payload = infer_with_retry(predictor, image_path, part)
            if status != "ok":
                return status, payload
            width, height = payload[0], payload[1]
            instances.extend(payload[2])
        return "ok", (width, height, instances)
    return "failed", last_error or "unknown"


def merge_record(old, rel, width, height, run_prompts, instances, conf):
    """把本次新跑的 Prompt 合并进旧记录。"""
    done = dict((old or {}).get("done", {}))
    kept = [i for i in (old or {}).get("inst", []) if i["p"] not in run_prompts]
    for prompt in run_prompts:
        done[prompt] = conf
    return {
        "rel": rel,
        "w": width,
        "h": height,
        "done": done,
        "inst": kept + instances,
    }


def valid_instances(record):
    """读取缓存后应用：Prompt 范围 + 置信度下限 + 结构过滤。"""
    height = record["h"]
    for inst in record.get("inst", []):
        if inst["p"] not in cfg.TEXT_PROMPTS:
            continue
        if inst["c"] < cfg.SAM3_CONF:
            continue
        if hc.structure_filtered(inst["poly"], inst["p"], height):
            continue
        yield inst


def export_views(samples, cache, output_dir):
    """从缓存派生 YOLO 标签 / 目标信息文件 / 统计。"""
    labels_dir = output_dir / "sam3_labels"
    info_lines = []
    image_lines = []
    prompt_img_count = Counter()
    bucket_prompt = defaultdict(Counter)
    bucket_total = Counter()

    for sample in samples:
        record = cache.get(sample["rel"])
        if record is None:
            continue

        image_lines.append(str(sample["image_path"]))
        bucket_total[sample["device_label"]] += 1

        yolo_lines = []
        found = []
        for inst in valid_instances(record):
            class_id = cfg.TEXT_PROMPTS.index(inst["p"])
            yolo_lines.append(
                hc.poly_to_yolo_line(class_id, inst["poly"], record["w"], record["h"])
            )
            if inst["p"] not in found:
                found.append(inst["p"])

        for prompt in found:
            prompt_img_count[prompt] += 1
            bucket_prompt[sample["device_label"]][prompt] += 1

        if cfg.EXPORT_SAM3_YOLO_LABELS and yolo_lines:
            label_path = (labels_dir / sample["rel"]).with_suffix(".txt")
            hc.write_text(label_path, "\n".join(yolo_lines) + "\n")
            ordered = [p for p in cfg.TEXT_PROMPTS if p in found]
            info_lines.append(f"{label_path}:{','.join(ordered)}")

    if cfg.EXPORT_SAM3_YOLO_LABELS:
        hc.write_text(
            output_dir / "sam3_target_info.txt",
            "\n".join(info_lines) + ("\n" if info_lines else ""),
        )
        hc.write_text(
            output_dir / "total_images_path_info.txt",
            "\n".join(image_lines) + ("\n" if image_lines else ""),
        )

    hc.write_json(
        output_dir / "sam3_prompt_stats.json",
        {
            "text_prompts": cfg.TEXT_PROMPTS,
            "sam3_conf": cfg.SAM3_CONF,
            "images_with_cache": len(image_lines),
            "images_with_target": len(info_lines),
            "prompt_image_count": dict(prompt_img_count),
            "by_device_bucket": {
                bucket: {
                    "images": bucket_total[bucket],
                    "prompt_image_count": dict(bucket_prompt[bucket]),
                }
                for bucket in bucket_total
            },
        },
    )
    return len(info_lines), len(image_lines)


def main():
    cfg.apply_cli()
    batch_date, image_dir, output_dir, sam3_dir = hc.resolve_batch_dirs()
    sam3_dir.mkdir(parents=True, exist_ok=True)

    samples = hc.collect_samples(image_dir)
    if not samples:
        print(f"未找到可处理样本：{image_dir}")
        return

    cache_path = hc.sam3_cache_path(sam3_dir)
    cache, cache_meta = hc.load_jsonl(cache_path)
    hc.check_cache_source(cache_meta, image_dir, cache_path)

    todo = []
    for sample in samples:
        missing = prompts_to_run(cache.get(sample["rel"]), cfg.TEXT_PROMPTS, cfg.SAM3_CONF)
        if missing:
            todo.append((sample, missing))

    print(f"[阶段1 SAM3] 批次：{batch_date}")
    print(f"输入：{image_dir}")
    print(f"SAM3 共享目录：{sam3_dir}")
    print(f"任务输出目录（本阶段不用）：{output_dir}")
    print(f"样本：{len(samples)}，需要推理：{len(todo)}，已缓存：{len(samples) - len(todo)}")
    for line in cfg.describe():
        print(line)

    stats = Counter()
    failed_rows = []

    if todo:
        print("正在加载 SAM3 模型...")
        predictor = create_predictor()
        print("SAM3 模型加载完成，开始推理。")

        meta = {
            "kind": "sam3",
            "model": str(cfg.SAM3_MODEL_PATH),
            "image_dir": str(image_dir),
        }
        with hc.JsonlAppender(cache_path, meta=meta) as writer:
            with tqdm(total=len(todo), desc="SAM3", unit="img", dynamic_ncols=True) as bar:
                for sample, missing in todo:
                    status, payload = infer_with_retry(
                        predictor, sample["image_path"], missing
                    )
                    if status == "ok":
                        width, height, instances = payload
                        record = merge_record(
                            cache.get(sample["rel"]),
                            sample["rel"],
                            width,
                            height,
                            missing,
                            instances,
                            cfg.SAM3_CONF,
                        )
                        cache[sample["rel"]] = record
                        writer.write(record)
                        stats["ok"] += 1
                        stats["with_target"] += int(bool(instances))
                    else:
                        stats["failed"] += 1
                        failed_rows.append(f"{sample['rel']}\t{payload}")
                        tqdm.write(f"推理失败：{sample['rel']}；{payload}")

                    bar.update(1)
                    bar.set_postfix(
                        ok=stats["ok"], hit=stats["with_target"], failed=stats["failed"]
                    )

        cleanup_cuda_memory()

    if failed_rows:
        hc.write_text(sam3_dir / "sam3_failed.txt", "\n".join(failed_rows) + "\n")

    # 无新推理时跳过全量重写标签（上万张会很慢）；需要刷新时删除 sam3_prompt_stats.json 再跑
    stats_path = sam3_dir / "sam3_prompt_stats.json"
    if todo or not stats_path.exists():
        with_target, total = export_views(samples, cache, sam3_dir)
    else:
        total = sum(1 for s in samples if s["rel"] in cache)
        with_target = sum(
            1
            for s in samples
            if s["rel"] in cache and any(True for _ in valid_instances(cache[s["rel"]]))
        )
        print(f"无新推理，跳过重新导出标签/统计（已有 {stats_path.name}）。")

    print("\n========== 阶段1 完成 ==========")
    print(f"本次推理成功：{stats['ok']}，失败：{stats['failed']}")
    print(f"缓存中图像：{total}，其中有目标：{with_target}")
    print(f"缓存：{cache_path}")
    print(f"目标信息文件：{sam3_dir / 'sam3_target_info.txt'}")


if __name__ == "__main__":
    main()
