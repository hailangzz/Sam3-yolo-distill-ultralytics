#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SAM3 文件夹批量自动标注

功能：
1. 只需要指定一个待标注图像文件夹。
2. SAM3 模型只加载一次，逐张执行文本 Prompt 检测与分割。
3. 将 SAM3 Mask 转换为 YOLO Segmentation 格式。
4. 每张图片生成一个同名 TXT 标注文件。
5. 默认将标注文件保存到输入文件夹下的 Sam3_auto_labels 目录。
6. 默认递归扫描子文件夹，并在输出目录中保留相对目录结构。
7. 已存在的 TXT 默认跳过，避免覆盖之前的人工修订结果。
8. 无有效目标时生成空 TXT，作为 YOLO 负样本标注。
9. 保留原程序的结构过滤逻辑、静默推理、CUDA 显存清理和 OOM 重试。
"""

# 必须在 import torch 之前设置
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import gc
import contextlib
import io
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


# 支持的图片格式
IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp",
    ".tif", ".tiff", ".webp",
}

# OOM 后最多重试次数
MAX_OOM_RETRIES = 1

# 需要进行目标结构筛选的 Prompt：
# 对这些类别，如果 Mask 的纵向中心位于图片上半部分，则过滤。
FILTER_PROMPTS = {
    "rug or carpet",
    "Cables or wires on the ground",
    "Plastic sheets or plastic bags on the ground",
    "Liquid stains on the ground",
}


# ============================================================
# 静默输出工具
# ============================================================

@contextlib.contextmanager
def suppress_output():
    """屏蔽 Ultralytics、SAM3 及第三方库的普通 stdout/stderr 输出。"""
    stdout = io.StringIO()
    stderr = io.StringIO()
    with contextlib.redirect_stdout(stdout):
        with contextlib.redirect_stderr(stderr):
            yield


# ============================================================
# CUDA 显存工具
# ============================================================

def cleanup_cuda_memory():
    """清理 Python 垃圾对象以及 PyTorch CUDA Cache。"""
    gc.collect()

    if torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        torch.cuda.empty_cache()


# ============================================================
# 创建并加载 SAM3 Predictor
# ============================================================

def create_predictor():
    """创建 SAM3 Semantic Predictor 并加载模型。"""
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
# 收集图像路径
# ============================================================

def collect_image_paths(image_dir):
    """
    收集输入文件夹中的图片。

    RECURSIVE=True：递归扫描子文件夹。
    RECURSIVE=False：只扫描当前文件夹，不扫描子文件夹。

    自动排除输出标注目录，避免递归扫描时把输出目录纳入遍历。
    """
    if not image_dir.exists():
        raise FileNotFoundError(f"输入图像文件夹不存在：{image_dir}")

    if not image_dir.is_dir():
        raise NotADirectoryError(f"输入路径不是文件夹：{image_dir}")

    output_dir = LABEL_OUTPUT_DIR.expanduser().resolve()

    if RECURSIVE:
        candidates = image_dir.rglob("*")
    else:
        candidates = image_dir.iterdir()

    image_paths = []

    for path in candidates:
        if not path.is_file():
            continue

        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        # 排除输出目录内部文件
        try:
            path.resolve().relative_to(output_dir)
            continue
        except ValueError:
            pass

        image_paths.append(path)

    return sorted(image_paths)


# ============================================================
# 获取图片对应的 Label 路径
# ============================================================

def get_label_path(image_path):
    """
    根据图片路径生成 TXT 路径。

    如果启用递归扫描，则在输出目录中保留输入图片的相对目录结构。
    """
    relative_path = image_path.relative_to(IMAGE_DIR.expanduser().resolve())
    return (LABEL_OUTPUT_DIR.expanduser() / relative_path).with_suffix(".txt")


# ============================================================
# 获取图片尺寸
# ============================================================

def get_image_size(image_path, result=None):
    """优先从推理结果读取原图尺寸，否则使用 PIL 读取。"""
    if result is not None:
        orig_shape = getattr(result, "orig_shape", None)
        if orig_shape is not None:
            height, width = orig_shape[:2]
            return int(width), int(height)

    with Image.open(image_path) as image:
        return image.size


# ============================================================
# 判断单个目标是否应该被过滤
# ============================================================

def should_filter_target(polygon, class_id, image_height):
    """保留原程序的结构过滤规则。"""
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


# ============================================================
# SAM3 Mask -> YOLO Segmentation
# ============================================================

def masks_to_yolo_labels(result, image_width, image_height):
    """将 SAM3 segmentation mask 转换为 YOLO Segmentation 格式。"""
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


# ============================================================
# SAM3 单张图片推理
# ============================================================

def run_sam3_inference(predictor, image_path):
    """执行一次 SAM3 文本提示推理。"""
    with suppress_output():
        predictor.set_image(str(image_path))

        with torch.inference_mode():
            results = predictor(text=TEXT_PROMPTS)

    return results


# ============================================================
# 处理单张图片
# ============================================================

def process_one_image(predictor, image_path, label_path):
    """
    处理单张图片并写入 YOLO Segmentation TXT。

    返回：
        success：有有效目标，已生成 TXT
        no_target：没有有效目标，已生成空 TXT
        failed：普通异常
        cuda_oom：CUDA 显存不足
    """
    results = None

    try:
        results = run_sam3_inference(
            predictor=predictor,
            image_path=image_path,
        )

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

        # 释放推理结果，降低显存占用
        del results
        results = None

        # 有目标写入对应标签；无目标则创建空 TXT。
        label_path.parent.mkdir(parents=True, exist_ok=True)

        with label_path.open("w", encoding="utf-8") as f:
            if all_labels:
                f.write("\n".join(all_labels))
                f.write("\n")

        return "success" if all_labels else "no_target"

    except torch.cuda.OutOfMemoryError:
        results = None
        cleanup_cuda_memory()
        return "cuda_oom"

    except Exception as exc:
        results = None
        return "failed", str(exc)

    finally:
        results = None
        gc.collect()


# ============================================================
# CUDA OOM 重试
# ============================================================

def process_one_image_with_retry(predictor, image_path, label_path):
    """CUDA OOM 后清理显存并重试指定次数。"""
    for attempt in range(MAX_OOM_RETRIES + 1):
        if attempt > 0:
            cleanup_cuda_memory()

        status = process_one_image(
            predictor=predictor,
            image_path=image_path,
            label_path=label_path,
        )

        if status != "cuda_oom":
            return status

    return "failed"


# ============================================================
# 主函数
# ============================================================

def main():
    image_dir = IMAGE_DIR.expanduser().resolve()

    if not image_dir.exists():
        raise FileNotFoundError(f"输入图像文件夹不存在：{image_dir}")

    if not image_dir.is_dir():
        raise NotADirectoryError(f"输入路径不是文件夹：{image_dir}")

    # 收集图片
    image_paths = collect_image_paths(image_dir)
    total_count = len(image_paths)

    if total_count == 0:
        print(f"输入文件夹中没有找到支持格式的图片：{image_dir}")
        return

    # 统计信息
    success_count = 0
    no_target_count = 0
    skip_count = 0
    failed_count = 0

    # 创建输出目录
    LABEL_OUTPUT_DIR.expanduser().mkdir(parents=True, exist_ok=True)

    print(f"输入文件夹：{image_dir}")
    print(f"扫描到图片：{total_count} 张")
    print(f"标注输出目录：{LABEL_OUTPUT_DIR.expanduser()}")
    print("正在加载 SAM3 模型...")

    # 模型只加载一次
    predictor = create_predictor()

    print("SAM3 模型加载完成，开始批量标注。")

    with tqdm(
        total=total_count,
        desc="SAM3 Auto Label",
        unit="img",
        dynamic_ncols=True,
    ) as progress_bar:

        for image_path in image_paths:
            label_path = get_label_path(image_path)

            # 已存在标注文件则跳过
            if SKIP_EXISTING_LABEL and label_path.exists():
                skip_count += 1
                progress_bar.update(1)
                progress_bar.set_postfix(
                    success=success_count,
                    no_target=no_target_count,
                    skip=skip_count,
                    failed=failed_count,
                )
                continue

            status = process_one_image_with_retry(
                predictor=predictor,
                image_path=image_path,
                label_path=label_path,
            )

            if status == "success":
                success_count += 1
            elif status == "no_target":
                no_target_count += 1
            elif isinstance(status, tuple) and status[0] == "failed":
                failed_count += 1
                tqdm.write(f"处理失败：{image_path}；原因：{status[1]}")
            else:
                failed_count += 1
                tqdm.write(f"处理失败：{image_path}；状态：{status}")

            progress_bar.update(1)
            progress_bar.set_postfix(
                success=success_count,
                no_target=no_target_count,
                skip=skip_count,
                failed=failed_count,
            )

    cleanup_cuda_memory()

    print("\n========== 标注完成 ==========")
    print(f"图片总数：{total_count}")
    print(f"成功标注：{success_count}")
    print(f"无有效目标：{no_target_count}（已生成空 TXT）")
    print(f"跳过已有标注：{skip_count}")
    print(f"处理失败：{failed_count}")
    print(f"标注保存目录：{LABEL_OUTPUT_DIR.expanduser()}")




# ============================================================
# 配置：通常只需要修改这一部分
# ============================================================

# 待标注图像文件夹
ORIGIN_DIR = Path("/data/database/glassobstacleDetection/baidu_glassobstacle_images_2")

IMAGE_DIR = ORIGIN_DIR / "images"
# 标注文件输出目录
# 默认输出到输入文件夹下的 Sam3_auto_labels
LABEL_OUTPUT_DIR = ORIGIN_DIR / "Sam3_auto_labels"

# 文本 Prompt：类别 ID 按照列表顺序确定，从 0 开始
TEXT_PROMPTS = [
    "window with glass",
    "door with glass",
]

# SAM3 confidence
CONF = 0.45

# 是否递归扫描 IMAGE_DIR 下的所有子文件夹
RECURSIVE = True

# 是否跳过已经存在的标注文件
SKIP_EXISTING_LABEL = True

if __name__ == "__main__":
    main()
