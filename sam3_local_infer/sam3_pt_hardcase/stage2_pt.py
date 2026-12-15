#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
阶段 2：本地 pt 模型批量推理同一批图像

- 与阶段 1 使用同一套样本发现逻辑，rel 路径一一对应。
- 以较低置信度（PT_CACHE_CONF）缓存全部预测到
    pt_predictions_{模型名}_{签名}_c{conf}_s{imgsz}.jsonl
  比对阶段再用 PT_CONF_THRES 判定，调阈值不需要重新推理；
  模型文件变化 / conf / imgsz 变化会自动生成新缓存，不会误用旧结果。
- 独立进程运行：显存不与 SAM3 争用；若 pt 模型来自另一份 ultralytics fork，
  可通过 PT_ULTRALYTICS_ROOT（--pt-root）指定，不影响 SAM3 所用的版本。
- 兼容分割模型（保存多边形）和检测模型（只保存框）。
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import hc_config as cfg

sys.path.insert(0, str(cfg.PROJECT_ROOT))

import gc
from collections import Counter

from tqdm import tqdm

import hc_common as hc


def use_ultralytics_root():
    """在导入 ultralytics 之前决定使用哪一份源码。"""
    if cfg.PT_ULTRALYTICS_ROOT:
        root = Path(cfg.PT_ULTRALYTICS_ROOT).expanduser().resolve()
        if not (root / "ultralytics" / "__init__.py").is_file():
            raise FileNotFoundError(f"PT_ULTRALYTICS_ROOT 下没有 ultralytics 包：{root}")
        sys.path.insert(0, str(root))


def load_model():
    use_ultralytics_root()
    import torch
    import ultralytics
    from ultralytics import YOLO

    model_path = Path(cfg.PT_MODEL_PATH).expanduser().resolve()
    model = YOLO(str(model_path))
    print(f"ultralytics：{Path(ultralytics.__file__).parent}（{ultralytics.__version__}）")
    print(f"pt 模型：{model_path}，task={model.task}")
    print(f"pt 类别：{model.names}")
    return model, torch


def result_to_record(rel, result):
    height, width = int(result.orig_shape[0]), int(result.orig_shape[1])
    instances = []

    boxes = getattr(result, "boxes", None)
    masks = getattr(result, "masks", None)
    if boxes is not None and len(boxes) > 0:
        xyxy = boxes.xyxy.cpu().numpy()
        class_ids = boxes.cls.cpu().numpy().astype(int)
        confs = boxes.conf.cpu().numpy()
        polygons = masks.xy if masks is not None else None

        for idx in range(len(class_ids)):
            poly = None
            if polygons is not None and idx < len(polygons):
                if polygons[idx] is not None and len(polygons[idx]) >= 3:
                    poly = hc.round_poly(polygons[idx])
            instances.append(
                {
                    "id": int(class_ids[idx]),
                    "n": str(result.names.get(int(class_ids[idx]), class_ids[idx])),
                    "c": round(float(confs[idx]), 4),
                    "box": [round(float(v), 1) for v in xyxy[idx]],
                    "poly": poly,
                }
            )

    return {"rel": rel, "w": width, "h": height, "inst": instances}


def predict_chunk(model, chunk):
    """预测一组样本，返回 [(sample, record or None, error or None)]。"""
    paths = [str(item["image_path"]) for item in chunk]
    kwargs = dict(
        conf=cfg.PT_CACHE_CONF,
        iou=cfg.PT_NMS_IOU,
        imgsz=cfg.PT_IMGSZ,
        batch=len(paths),
        half=cfg.PT_HALF,
        verbose=False,
    )
    if cfg.PT_DEVICE:
        kwargs["device"] = cfg.PT_DEVICE

    try:
        results = model.predict(paths, **kwargs)
        return [
            (sample, result_to_record(sample["rel"], result), None)
            for sample, result in zip(chunk, results)
        ]
    except Exception:
        # 整批失败时退化为逐张，避免一张坏图拖垮整批
        outputs = []
        for sample in chunk:
            try:
                kwargs["batch"] = 1
                result = model.predict(str(sample["image_path"]), **kwargs)[0]
                outputs.append((sample, result_to_record(sample["rel"], result), None))
            except Exception as exc:
                outputs.append((sample, None, str(exc)))
        return outputs


def main():
    cfg.apply_cli()
    batch_date, image_dir, output_dir, sam3_dir = hc.resolve_batch_dirs()
    output_dir.mkdir(parents=True, exist_ok=True)

    samples = hc.collect_samples(image_dir)
    if not samples:
        print(f"未找到可处理样本：{image_dir}")
        return

    cache_path = hc.pt_cache_path(output_dir)
    cache, cache_meta = hc.load_jsonl(cache_path)
    hc.check_cache_source(cache_meta, image_dir, cache_path)
    todo = [s for s in samples if s["rel"] not in cache]

    print(f"[阶段2 PT] 批次：{batch_date}")
    print(f"任务输出目录：{output_dir}")
    print(f"SAM3 共享目录（本阶段不用）：{sam3_dir}")
    print(f"样本：{len(samples)}，需要推理：{len(todo)}，已缓存：{len(samples) - len(todo)}")
    print(f"缓存：{cache_path}")
    for line in cfg.describe():
        print(line)

    stats = Counter()
    failed_rows = []

    if todo:
        model, torch = load_model()
        meta = {
            "kind": "pt",
            "model": str(Path(cfg.PT_MODEL_PATH).expanduser().resolve()),
            "names": {str(k): v for k, v in model.names.items()},
            "conf": cfg.PT_CACHE_CONF,
            "imgsz": cfg.PT_IMGSZ,
            "image_dir": str(image_dir),
        }

        with hc.JsonlAppender(cache_path, meta=meta) as writer:
            with tqdm(total=len(todo), desc="PT", unit="img", dynamic_ncols=True) as bar:
                for start in range(0, len(todo), cfg.PT_BATCH):
                    chunk = todo[start : start + cfg.PT_BATCH]
                    for sample, record, error in predict_chunk(model, chunk):
                        if record is None:
                            stats["failed"] += 1
                            failed_rows.append(f"{sample['rel']}\t{error}")
                            tqdm.write(f"推理失败：{sample['rel']}；{error}")
                            continue
                        writer.write(record)
                        stats["ok"] += 1
                        stats["with_pred"] += int(bool(record["inst"]))
                    bar.update(len(chunk))
                    bar.set_postfix(
                        ok=stats["ok"], hit=stats["with_pred"], failed=stats["failed"]
                    )

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if failed_rows:
        hc.write_text(output_dir / "pt_failed.txt", "\n".join(failed_rows) + "\n")

    print("\n========== 阶段2 完成 ==========")
    print(f"本次推理成功：{stats['ok']}，失败：{stats['failed']}")
    print(f"缓存：{cache_path}")


if __name__ == "__main__":
    main()
