#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SAM3 批量自动标注

功能：
1. SAM3 模型只加载一次
2. 从 total_images_path_info.txt 逐张读取图片
3. 使用文本 Prompt 进行 SAM3 自动检测/分割
4. 将 SAM3 Mask 转换为 YOLO Segmentation Label
5. 有检测目标：
   - 生成 .txt Label
   - 将 Label 路径 + 检测到的 Prompt 写入 info 文件
6. 无检测目标：
   - 不生成 .txt Label
   - 不写入 info 文件
7. 已存在 Label 的图片可以跳过
8. 单张图片异常不会影响后续图片
9. 最后输出处理统计信息
10. 目标结构筛选：
    - rug or carpet
    - Cables or wires on the ground
    - Plastic sheets or plastic bags on the ground
    - Liquid stains on the ground

    对以上目标：
        y_center = (y_min + y_max) / 2

    如果：
        y_center < image_height / 2

    则过滤该目标，不作为有效 Mask。

    person 不参与该过滤。

11. CUDA 显存保护：
    - inference_mode
    - 每张图片结束后释放 Results
    - gc.collect()
    - torch.cuda.empty_cache()
    - CUDA OOM 自动清理并重试一次
    - 显存监控
    - expandable_segments

12. 输出：
    - 不输出任何普通日志
    - 只显示 tqdm 处理进度条
"""

# ============================================================
# 必须在 import torch 之前设置
# ============================================================

import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


# ============================================================
# Imports
# ============================================================

import gc
import traceback
import contextlib
import io

from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

from ultralytics.models.sam import SAM3SemanticPredictor


# ============================================================
# 静默输出工具
# ============================================================


@contextlib.contextmanager
def suppress_output():
    """
    临时屏蔽 stdout / stderr。

    用于屏蔽：
    - Ultralytics 内部输出
    - SAM3 模型加载输出
    - 推理过程中的第三方库输出
    """

    stdout = io.StringIO()
    stderr = io.StringIO()

    with contextlib.redirect_stdout(stdout):
        with contextlib.redirect_stderr(stderr):
            yield


# ============================================================
# CUDA 显存工具
# ============================================================


def cleanup_cuda_memory(
    reason="",
):
    """
    清理 Python 垃圾对象以及 PyTorch CUDA Cache。
    """

    gc.collect()

    if torch.cuda.is_available():

        torch.cuda.empty_cache()

        try:
            torch.cuda.synchronize()
        except Exception:
            pass


def print_gpu_memory(
    prefix="",
):
    """
    保留原有函数，但不再打印任何信息。

    保持原有代码结构和调用关系不变。
    """

    if not torch.cuda.is_available():
        return

    try:

        allocated = torch.cuda.memory_allocated() / 1024**3

        reserved = torch.cuda.memory_reserved() / 1024**3

        max_allocated = torch.cuda.max_memory_allocated() / 1024**3

        free, total = torch.cuda.mem_get_info()

        free = free / 1024**3
        total = total / 1024**3

        cached = reserved - allocated

        # 保留计算逻辑，但不输出
        _ = (
            allocated,
            reserved,
            cached,
            free,
            total,
            max_allocated,
            prefix,
        )

    except Exception:
        pass


def reset_gpu_peak_memory():
    """
    重置 PyTorch 的历史峰值显存统计。
    """

    if not torch.cuda.is_available():
        return

    try:
        torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


# ============================================================
# 创建 SAM3 Predictor
# ============================================================


def create_predictor():
    """
    创建 SAM3 Semantic Predictor。
    """

    overrides = {
        "conf": CONF,
        "task": "segment",
        "mode": "predict",
        "model": MODEL_PATH,
        "save": False,
    }

    with suppress_output():

        predictor = SAM3SemanticPredictor(overrides=overrides)

    # 必须单独设置
    predictor.bpe_path = BPE_PATH

    return predictor


# ============================================================
# 提前加载 SAM3 模型
# ============================================================


def warmup_predictor(
    predictor,
):
    """
    提前加载 SAM3 模型。
    """

    with suppress_output():

        predictor.setup_model()

    print_gpu_memory(prefix="模型加载完成")


# ============================================================
# 读取图片路径
# ============================================================


def load_image_paths():
    """
    从 total_images_path_info.txt 中读取所有图片路径。

    自动：
    - 去除空行
    - 去除首尾空格
    - 去除重复路径
    """

    if not TOTAL_IMAGES_INFO.exists():

        raise FileNotFoundError(f"图片路径信息文件不存在：" f"{TOTAL_IMAGES_INFO}")

    image_paths = []

    with TOTAL_IMAGES_INFO.open("r", encoding="utf-8") as f:

        for line in f:

            image_path = line.strip()

            if not image_path:
                continue

            image_paths.append(Path(image_path))

    # 去重，同时保持原始顺序
    image_paths = list(dict.fromkeys(image_paths))

    return image_paths


# ============================================================
# 读取已经存在的 Label
# ============================================================


def load_existing_label_paths():
    """
    从 info 文件中读取已经记录过的 Label 路径。
    """

    existing_paths = set()

    if not INFO_OUTPUT_FILE.exists():
        return existing_paths

    with INFO_OUTPUT_FILE.open("r", encoding="utf-8") as f:

        for line in f:

            path = line.strip()

            if not path:
                continue

            label_path = path.split(":", 1)[0].strip()

            existing_paths.add(label_path)

    return existing_paths


# ============================================================
# 获取 Label 路径
# ============================================================


def get_label_path(
    image_path,
):
    """
    根据图片路径生成 Label 路径。
    """

    LABEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    return LABEL_OUTPUT_DIR / f"{image_path.stem}.txt"


# ============================================================
# 获取图片尺寸
# ============================================================


def get_image_size(
    image_path,
    result=None,
):
    """
    获取图片原始尺寸。
    """

    if result is not None:

        orig_shape = getattr(result, "orig_shape", None)

        if orig_shape is not None:

            height, width = orig_shape[:2]

            return (int(width), int(height))

    with Image.open(image_path) as image:

        width, height = image.size

    return width, height


# ============================================================
# 判断单个目标是否应该被过滤
# ============================================================


def should_filter_target(
    polygon,
    class_id,
    image_height,
):
    """
    判断当前 Mask 目标是否应该被过滤。
    """

    if class_id < 0:
        return False

    if class_id >= len(TEXT_PROMPTS):
        return False

    prompt = TEXT_PROMPTS[class_id]

    # 不属于需要过滤的目标
    if prompt not in FILTER_PROMPTS:
        return False

    # Polygon 无效
    if polygon is None:
        return False

    if len(polygon) < 3:
        return False

    # 提取 y
    y_values = []

    for point in polygon:

        if point is None:
            continue

        if len(point) < 2:
            continue

        y = float(point[1])

        y_values.append(y)

    if not y_values:
        return False

    # y_min / y_max
    y_min = min(y_values)
    y_max = max(y_values)

    # Mask 中心
    mask_y_center = (y_min + y_max) / 2.0

    # Image 中心
    image_y_center = image_height / 2.0

    # 判断
    if mask_y_center < image_y_center:

        return True

    return False


# ============================================================
# SAM3 Mask -> YOLO Segmentation
# ============================================================


def masks_to_yolo_labels(
    result,
    image_width,
    image_height,
):
    """
    将 SAM3 segmentation mask
    转换成 YOLO Segmentation 格式。
    """

    labels = []

    if result is None:
        return labels

    masks = getattr(result, "masks", None)

    boxes = getattr(result, "boxes", None)

    if masks is None:
        return labels

    if boxes is None:
        return labels

    polygons = getattr(masks, "xy", None)

    classes = getattr(boxes, "cls", None)

    if polygons is None:
        return labels

    if classes is None:
        return labels

    try:

        class_ids = classes.cpu().numpy().astype(int)

    except Exception:

        class_ids = classes.numpy().astype(int)

    if len(polygons) == 0:
        return labels

    # --------------------------------------------------------
    # 遍历每一个 Mask
    # --------------------------------------------------------

    for polygon, class_id in zip(polygons, class_ids):

        if polygon is None:
            continue

        if len(polygon) < 3:
            continue

        class_id = int(class_id)

        # ----------------------------------------------------
        # 结构过滤
        # ----------------------------------------------------

        if should_filter_target(
            polygon=polygon,
            class_id=class_id,
            image_height=image_height,
        ):

            continue

        # ----------------------------------------------------
        # 生成 YOLO Label
        # ----------------------------------------------------

        line = [str(class_id)]

        for point in polygon:

            x = float(point[0])
            y = float(point[1])

            x_norm = x / image_width

            y_norm = y / image_height

            x_norm = max(0.0, min(1.0, x_norm))

            y_norm = max(0.0, min(1.0, y_norm))

            line.append(f"{x_norm:.6f}")

            line.append(f"{y_norm:.6f}")

        labels.append(" ".join(line))

    return labels


# ============================================================
# 获取当前图片检测到的 Prompt
# ============================================================


def get_detected_prompts(
    result,
    image_height,
):
    """
    获取经过结构过滤之后的 Prompt。
    """

    detected_prompts = []

    if result is None:
        return detected_prompts

    boxes = getattr(result, "boxes", None)

    masks = getattr(result, "masks", None)

    if boxes is None:
        return detected_prompts

    if masks is None:
        return detected_prompts

    classes = getattr(boxes, "cls", None)

    polygons = getattr(masks, "xy", None)

    if classes is None:
        return detected_prompts

    if polygons is None:
        return detected_prompts

    try:

        class_ids = classes.cpu().numpy().astype(int)

    except Exception:

        class_ids = classes.numpy().astype(int)

    for polygon, class_id in zip(polygons, class_ids):

        class_id = int(class_id)

        # 结构过滤
        if should_filter_target(
            polygon=polygon,
            class_id=class_id,
            image_height=image_height,
        ):

            continue

        if class_id < 0:
            continue

        if class_id >= len(TEXT_PROMPTS):
            continue

        prompt = TEXT_PROMPTS[class_id]

        if prompt not in detected_prompts:

            detected_prompts.append(prompt)

    return detected_prompts


# ============================================================
# SAM3 单次推理
# ============================================================


def run_sam3_inference(
    predictor,
    image_path,
):
    """
    执行一次 SAM3 推理。
    """

    with suppress_output():

        predictor.set_image(str(image_path))

        with torch.inference_mode():

            results = predictor(text=TEXT_PROMPTS)

    return results


# ============================================================
# 处理单张图片
# ============================================================


def process_one_image(
    predictor,
    image_path,
    existing_label_paths,
):
    """
    处理单张图片。

    返回：

        label_path,
        detected_prompts,
        status

    status：

        success
        skip
        no_target
        failed
    """

    results = None

    try:

        if not image_path.exists():

            return (None, [], "failed")

        label_path = get_label_path(image_path)

        # ----------------------------------------------------
        # 已经存在 Label
        # ----------------------------------------------------

        if SKIP_EXISTING_LABEL:

            if label_path.exists():

                return (label_path, [], "skip")

            if str(label_path) in existing_label_paths:

                return (label_path, [], "skip")

        # ----------------------------------------------------
        # SAM3 推理
        # ----------------------------------------------------

        results = run_sam3_inference(
            predictor=predictor,
            image_path=image_path,
        )

        # ----------------------------------------------------
        # 检查结果
        # ----------------------------------------------------

        if results is None:

            return (None, [], "no_target")

        # ----------------------------------------------------
        # 统一成 list
        # ----------------------------------------------------

        if not isinstance(results, (list, tuple)):

            results = [results]

        all_labels = []

        all_detected_prompts = []

        # ----------------------------------------------------
        # 遍历 Result
        # ----------------------------------------------------

        for result in results:

            (image_width, image_height) = get_image_size(image_path, result)

            labels = masks_to_yolo_labels(
                result=result,
                image_width=image_width,
                image_height=image_height,
            )

            all_labels.extend(labels)

            detected_prompts = get_detected_prompts(
                result=result,
                image_height=image_height,
            )

            for prompt in detected_prompts:

                if prompt not in all_detected_prompts:

                    all_detected_prompts.append(prompt)

        # ----------------------------------------------------
        # 立即删除 SAM3 Results
        # ----------------------------------------------------

        del results
        results = None

        # ----------------------------------------------------
        # 没有有效目标
        # ----------------------------------------------------

        if not all_labels:

            return (None, [], "no_target")

        # ----------------------------------------------------
        # 生成 Label
        # ----------------------------------------------------

        LABEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        with label_path.open("w", encoding="utf-8") as f:

            f.write("\n".join(all_labels))

            f.write("\n")

        return (label_path, all_detected_prompts, "success")

    except torch.cuda.OutOfMemoryError:

        results = None

        cleanup_cuda_memory(reason="CUDA OOM")

        return (None, [], "cuda_oom")

    except Exception:

        # 不再输出 traceback
        results = None

        return (None, [], "failed")

    finally:

        results = None

        gc.collect()


# ============================================================
# CUDA OOM 重试
# ============================================================


def process_one_image_with_retry(
    predictor,
    image_path,
    existing_label_paths,
    max_retries=1,
):
    """
    CUDA OOM 专用恢复机制。

    第一次 OOM：
        cleanup_cuda_memory()
        ↓
        重试一次

    第二次仍然 OOM：
        判定 failed

    普通异常：
        不重试。
    """

    for attempt in range(max_retries + 1):

        if attempt > 0:

            cleanup_cuda_memory(reason=(f"第 {attempt} 次 OOM 重试前"))

        (label_path, detected_prompts, status) = process_one_image(
            predictor=predictor,
            image_path=image_path,
            existing_label_paths=(existing_label_paths),
        )

        # ----------------------------------------------------
        # 正常结束
        # ----------------------------------------------------

        if status != "cuda_oom":

            return (label_path, detected_prompts, status)

        # ----------------------------------------------------
        # OOM
        # ----------------------------------------------------

        cleanup_cuda_memory(reason="OOM 后清理")

    # --------------------------------------------------------
    # 所有重试都失败
    # --------------------------------------------------------

    return (None, [], "failed")


# ============================================================
# 主函数
# ============================================================


def main():

    # --------------------------------------------------------
    # 读取图片路径
    # --------------------------------------------------------

    image_paths = load_image_paths()

    total_count = len(image_paths)

    if total_count == 0:
        return

    # --------------------------------------------------------
    # 创建输出目录
    # --------------------------------------------------------

    LABEL_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------
    # 读取已有 Info
    # --------------------------------------------------------

    existing_label_paths = load_existing_label_paths()

    # --------------------------------------------------------
    # 创建 SAM3 Predictor
    # --------------------------------------------------------

    predictor = create_predictor()

    # --------------------------------------------------------
    # 提前加载模型
    # --------------------------------------------------------

    warmup_predictor(predictor)

    # --------------------------------------------------------
    # 统计
    # --------------------------------------------------------

    success_count = 0
    skip_count = 0
    no_target_count = 0
    failed_count = 0

    # --------------------------------------------------------
    # 打开 Info 文件
    # --------------------------------------------------------

    with INFO_OUTPUT_FILE.open("a", encoding="utf-8") as info_file:

        # ====================================================
        # 唯一终端输出：进度条
        # ====================================================

        with tqdm(
            total=total_count,
            desc="SAM3 Auto Label",
            unit="img",
            dynamic_ncols=True,
        ) as progress_bar:

            # ------------------------------------------------
            # 顺序处理
            # ------------------------------------------------

            for index, image_path in enumerate(image_paths, start=1):

                # --------------------------------------------
                # 单张图片处理
                # --------------------------------------------

                (label_path, detected_prompts, status) = process_one_image_with_retry(
                    predictor=predictor,
                    image_path=image_path,
                    existing_label_paths=(existing_label_paths),
                    max_retries=1,
                )

                # --------------------------------------------
                # 成功
                # --------------------------------------------

                if status == "success":

                    success_count += 1

                    prompt_info = ",".join(detected_prompts)

                    info_file.write(f"{label_path}:" f"{prompt_info}\n")

                    info_file.flush()

                    existing_label_paths.add(str(label_path))

                # --------------------------------------------
                # 已存在
                # --------------------------------------------

                elif status == "skip":

                    skip_count += 1

                # --------------------------------------------
                # 无有效目标
                # --------------------------------------------

                elif status == "no_target":

                    no_target_count += 1

                # --------------------------------------------
                # 失败
                # --------------------------------------------

                elif status == "failed":

                    failed_count += 1

                # --------------------------------------------
                # 更新进度条
                # --------------------------------------------

                progress_bar.update(1)

                progress_bar.set_postfix(
                    success=success_count,
                    skip=skip_count,
                    no_target=no_target_count,
                    failed=failed_count,
                )


# ============================================================
# 配置
# ============================================================

# SAM3 模型
MODEL_PATH = "/data/Sam3-yolo-distill-ultralytics/" "Sam3-yolo-distill/models/sam3.pt"

# SAM3 BPE tokenizer
BPE_PATH = (
    "/data/Sam3-yolo-distill-ultralytics/"
    "Sam3-yolo-distill/models/"
    "bpe_simple_vocab_16e6.txt.gz"
)

# 图片路径列表
TOTAL_IMAGES_INFO = Path(
    "/data/database/aws_origin_sample/images/" "total_images_path_info.txt"
)


# ============================================================
# 文本 Prompt
# ============================================================

# TEXT_PROMPTS = [
#     "person",
#     "rug or carpet",
#     "Cables or wires on the ground",
#     "Plastic sheets or plastic bags on the ground",
#     "Liquid stains on the ground",
# ]

# 玻璃窗、玻璃门检测
TEXT_PROMPTS = [
    "window with glass",
    "door with glass"
]


# 是否跳过已经存在的 Label
SKIP_EXISTING_LABEL = True


# ============================================================
# SAM3 confidence
# ============================================================

"""
0.25 → 原始
0.35 → 比较温和
0.40 → 当前
0.50 → 比较严格
0.60 → 非常严格
"""

CONF = 0.40


# ============================================================
# 需要进行目标结构筛选的 Prompt
#
# 以下目标用于过滤：
# 目标只出现在图片上半部分的 Mask
# 将被过滤掉。
# ============================================================

FILTER_PROMPTS = {
    "rug or carpet",
    "Cables or wires on the ground",
    "Plastic sheets or plastic bags on the ground",
    "Liquid stains on the ground",
}


# ============================================================
# 输出路径
# ============================================================

LABEL_OUTPUT_DIR = TOTAL_IMAGES_INFO.parent / "Sam3_auto_labels"

prompt_string = "_".join(TEXT_PROMPTS)

INFO_OUTPUT_FILE = TOTAL_IMAGES_INFO.parent / (
    f"total_{prompt_string}" f"_Sam3_auto_labels_save_info.txt"
)


# ============================================================
# Entry
# ============================================================

if __name__ == "__main__":
    main()
