#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SAM3 + 本地 pt 模型 共同推理 -> Hardcase 挖掘：统一配置

所有阶段（stage1_sam3 / stage2_pt / stage3_compare / run_pipeline）共用这里的配置。
日常使用只需要改本文件，或者用命令行参数临时覆盖（见 apply_cli）。
"""

import argparse
from pathlib import Path

# 项目根目录：.../Sam3-yolo-distill-ultralytics
PROJECT_ROOT = Path(__file__).resolve().parents[2]


# ============================================================
# 数据路径
# ============================================================

# 设备端样本根目录，其下按 date_YYYYMMDD 分批：
#   {DATA_ROOT}/{BATCH_DATE}/{device_sn}/{YYYYMMDD}/{exist|middle|null}/*.jpg
DATA_ROOT = Path("/data/database/aws_origin_sample/images/wire_detection")

# 输出根目录，其下同样按 date_YYYYMMDD 分批
OUTPUT_ROOT = Path(
    "/data/database/aws_origin_sample/images/wire_detection_sam3_hardcases"
)

# 当前处理批次；切换新数据只改这里（或命令行 --batch）
BATCH_DATE = "date_20261204"

# 直接指定待预测的图像文件夹（命令行 --image-dir），优先级高于 DATA_ROOT + BATCH_DATE。
# 可以是任意文件夹（递归扫描）；不符合设备端 {设备}/{日期}/{exist|middle|null}/ 结构的图像
# 会归入 "unknown" 桶。输出目录默认为 OUTPUT_ROOT/{该文件夹名}，也可用 OUT_DIR 直接指定。
IMAGE_DIR = None

# 本任务输出目录（命令行 --out-dir）：pt 缓存、hardcases、比对清单。
# 不同 pt 模型用不同目录（如 wire_segment / carpet_segment），互不覆盖。
OUT_DIR = None

# 共享 SAM3 结果目录（命令行 --sam3-dir）：缓存、标签、target_info。
# 多个 pt 任务可共用，避免重复推理。
# 默认：若指定了 OUT_DIR，则为 OUT_DIR 父目录下的 sam3/；否则 OUTPUT_ROOT/{批次}/sam3/
SAM3_DIR = None

# 处理哪些设备预测桶；"unknown" 为不符合设备端目录结构的图像
PROCESS_BUCKETS = ["exist", "middle", "null", "unknown"]

# 每桶最多处理多少张；None 表示不限制
MAX_IMAGES_PER_BUCKET = {"exist": None, "middle": None, "null": None}

# 冒烟测试用：每桶均匀抽样 N 张（覆盖 MAX_IMAGES_PER_BUCKET）；None 表示不启用
LIMIT_PER_BUCKET = None


# ============================================================
# 阶段 1：SAM3
# ============================================================

SAM3_MODEL_PATH = (
    "/data/Sam3-yolo-distill-ultralytics/Sam3-yolo-distill/models/sam3.pt"
)
SAM3_BPE_PATH = (
    "/data/Sam3-yolo-distill-ultralytics/Sam3-yolo-distill/models/"
    "bpe_simple_vocab_16e6.txt.gz"
)

# 所有想要的目标字符串，一次推理全部获取；以后新增 Prompt 只会补跑新增部分。
# 顺序决定 YOLO 导出时的 class_id。
TEXT_PROMPTS = [
    "wires",
]

# SAM3 推理置信度（命令行 --sam3-conf）。
# 它是缓存里保留的最低置信度：调高无需重新推理；调低时只会对受影响的 Prompt 补跑。
SAM3_CONF = 0.40

# 结构过滤：以下 Prompt 的目标若 Mask 纵向中心在图像上半部分则丢弃（与原脚本一致）。
# 过滤发生在“读取缓存之后”，所以调整它不需要重新推理。
APPLY_STRUCTURE_FILTER = True
FILTER_PROMPTS = {
    "rug or carpet",
    "Cables or wires on the ground",
    "Plastic sheets or plastic bags on the ground",
    "Liquid stains on the ground",
}

# 是否额外导出 SAM3 的 YOLO-seg 标签 + 目标信息文件（格式同 sam3_predict.py）
EXPORT_SAM3_YOLO_LABELS = True

MAX_OOM_RETRIES = 1


# ============================================================
# 阶段 2：本地 pt 模型
# ============================================================

# 本地项目模型 .pt 路径（必填，或命令行 --pt-model）
PT_MODEL_PATH = None

# 若 pt 模型是用另一份 ultralytics（fork）训练的，在这里填那份源码根目录。
# 阶段 2 会优先从该目录导入 ultralytics（阶段 2 独立进程，不影响 SAM3）。
# 为 None 时使用本项目的 ultralytics。
PT_ULTRALYTICS_ROOT = None

# 推理时保留的最低置信度（缓存下限，比对时再用 PT_CONF_THRES 判定）。
# 若命令行 --pt-conf 比它还低，会自动降到 --pt-conf，保证缓存里有足够的候选。
PT_CACHE_CONF = 0.10
PT_NMS_IOU = 0.7
PT_IMGSZ = 640
PT_BATCH = 16
PT_DEVICE = None  # None 自动选择；也可 "cuda:0" / "cpu"
PT_HALF = False


# ============================================================
# 阶段 3：比对与 hardcase 判定
# ============================================================

# pt 类别 -> SAM3 Prompt 列表（键可以是类别名或类别 id）。
# 一个 pt 类别可对应多个 Prompt，比对时这些 Prompt 的 SAM3 结果取并集。
# 例如 {"wire": ["Cables or wires on the ground", "wires"]}。
# 命令行：--map wire="Cables or wires on the ground" ，一对多可用
#   --map wire="a|b" 或重复 --map wire=a --map wire=b
# 未映射的 Prompt 只做 SAM3 标注，不参与 hardcase 比对。
# 仅当 pt 恰好 1 类且 TEXT_PROMPTS 恰好 1 个时允许省略映射；否则必须显式给出。
PT_CLASS_TO_PROMPT = {}

# pt 模型的“部署置信度”（命令行 --pt-conf）：>= 该值才算 pt 检出。
# 只在比对阶段使用，调整它不需要重新推理。
PT_CONF_THRES = 0.25

# SAM3 迟滞阈值：
#   >= SAM3_POS_CONF 才算“SAM3 确信有目标”（用于判定 pt 漏检）   命令行 --sam3-pos-conf
#   >= SAM3_NEG_CONF 的任何实例都算“SAM3 有候选”（用于判定 pt 误检，及 IoU 计算）
#   两者之间的灰区不会单独触发漏检，避免把 SAM3 自己拿不准的样本当 hardcase
# 联动规则（apply_cli 末尾统一处理，保证三个阈值不会互相矛盾）：
#   SAM3_NEG_CONF 为 None 时等于 SAM3_CONF；且不会低于 SAM3_CONF（缓存里没有更低的数据）
#   SAM3_POS_CONF 不会低于 SAM3_NEG_CONF
SAM3_POS_CONF = 0.50
SAM3_NEG_CONF = None

# 对比用的栅格画布宽度（高度按比例）；细长目标（电线）建议不要太小
COMPARE_CANVAS_WIDTH = 480

# Mask 面积占画布比例低于该值，视为噪点（无目标）
MIN_AREA_RATIO = 0.0003

# 双方都检出但 并集 IoU 低于该值 -> 判为定位/分割 hardcase
IOU_HARD = 0.30

# 覆盖率低于该值判为“一侧明显缺失”，用于区分 partial_miss / partial_false
PARTIAL_RATIO = 0.50

# 启用的 hardcase 类型及优先级（靠前者作为样本主类型，决定存放目录）
#   pt_miss          SAM3 有、pt 无          -> pt 漏检（FN）
#   pt_false         pt 有、SAM3 无          -> pt 误检（FP）
#   pt_partial_miss  都有，pt 只覆盖了 SAM3 的一小部分  -> pt 分割不全
#   pt_partial_false 都有，pt 比 SAM3 多出大片区域     -> pt 多分/误分
#   pt_low_iou       都有，IoU 低且不属于以上两种
HARDCASE_TYPES = [
    "pt_miss",
    "pt_false",
    "pt_partial_miss",
    "pt_partial_false",
    "pt_low_iou",
]


# ============================================================
# 导出：hardcase 样本集 + X-AnyLabeling JSON
# ============================================================

# 图像存放方式：copy / hardlink / symlink
LINK_MODE = "copy"

# 目标文件已存在时是否覆盖。默认 False：保护你已经在 X-AnyLabeling 里审核/修改过的 JSON。
# 注意：调整阈值重跑比对后，旧阈值导出的样本不会被删除，只有清单(manifest)是最新的。
OVERWRITE_EXPORT = False

# JSON 中写入哪些标注：
#   sam3 : 仅 SAM3 标注
#   pt   : 仅 pt 标注
#   both : 两者都写，pt 标注 label 加前缀 PT_LABEL_PREFIX，便于审核时区分
JSON_SHAPES = "both"
PT_LABEL_PREFIX = "pt_"

# JSON 里只导出被比对的 Prompt（False）；True 则连同其它 Prompt 的 SAM3 标注一起写
JSON_INCLUDE_ALL_PROMPTS = False

# 未映射到任何 pt 类别的 SAM3 Prompt，导出 JSON 时用的兜底 label（未配置则用 Prompt 原文）。
# 已映射的 Prompt / pt 实例一律用 pt 类别名作为 JSON label，便于审核后直接训练。
PROMPT_TO_LABEL = {
    "wires": "wire",
    "person": "person",
    "rug or carpet": "carpet",
    "Cables or wires on the ground": "wire",
    "Plastic sheets or plastic bags on the ground": "plastic",
    "Liquid stains on the ground": "liquid",
}

LABELME_VERSION = "5.5.0"


# ============================================================
# 命令行覆盖
# ============================================================

def apply_cli(argv=None):
    """解析命令行并覆盖本模块配置；使用 parse_known_args，可与其它参数共存。"""
    import sys

    module = sys.modules[__name__]

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--image-dir", help="待预测的图像文件夹（递归扫描，任意目录结构）")
    parser.add_argument(
        "--out-dir",
        help="本任务输出目录（pt 缓存 / hardcases / 比对清单；默认 OUTPUT_ROOT/{图像文件夹名}）",
    )
    parser.add_argument(
        "--sam3-dir",
        help="共享 SAM3 结果目录（默认：--out-dir 的父目录/sam3，便于多个 pt 任务复用）",
    )
    parser.add_argument("--batch", help="批次目录名，如 date_20261204（等价于 DATA_ROOT/批次）")
    parser.add_argument("--data-root")
    parser.add_argument("--out-root")
    parser.add_argument("--pt-model", help="本地 pt 模型路径")
    parser.add_argument("--pt-root", help="pt 模型对应的 ultralytics 源码根目录")
    parser.add_argument(
        "--limit-per-bucket", type=int, help="每桶均匀抽样 N 张（冒烟测试）"
    )
    parser.add_argument(
        "--prompt", action="append", help="SAM3 Prompt，可重复；给出则替换 TEXT_PROMPTS"
    )
    parser.add_argument(
        "--prompts", nargs="+", help="SAM3 Prompt（一次写多个），可与 --prompt 混用"
    )
    parser.add_argument("--sam3-conf", type=float, help="SAM3 预测阈值（0~1）")
    parser.add_argument(
        "--sam3-pos-conf", type=float, help="SAM3 “确信有目标”阈值（判 pt 漏检），默认 0.5"
    )
    parser.add_argument("--pt-conf", type=float, help="pt 模型预测阈值（0~1）")
    parser.add_argument(
        "--map",
        action="append",
        help='pt类别=SAM3 Prompt，一对多用 | 或重复：wire="a|b" / --map wire=a --map wire=b',
    )
    parser.add_argument("--buckets", help="逗号分隔，如 exist,middle")
    parser.add_argument("--link-mode", choices=["copy", "hardlink", "symlink"])
    parser.add_argument("--json-shapes", choices=["sam3", "pt", "both"])
    args, _ = parser.parse_known_args(argv)

    if args.image_dir:
        module.IMAGE_DIR = Path(args.image_dir)
    if args.out_dir:
        module.OUT_DIR = Path(args.out_dir)
    if args.sam3_dir:
        module.SAM3_DIR = Path(args.sam3_dir)
    if args.batch:
        module.BATCH_DATE = args.batch
    if args.data_root:
        module.DATA_ROOT = Path(args.data_root)
    if args.out_root:
        module.OUTPUT_ROOT = Path(args.out_root)
    if args.pt_model:
        module.PT_MODEL_PATH = args.pt_model
    if args.pt_root:
        module.PT_ULTRALYTICS_ROOT = args.pt_root
    if args.limit_per_bucket is not None:
        module.LIMIT_PER_BUCKET = args.limit_per_bucket
    prompts = list(args.prompt or []) + list(args.prompts or [])
    if prompts:
        module.TEXT_PROMPTS = list(dict.fromkeys(p.strip() for p in prompts if p.strip()))
    if args.sam3_conf is not None:
        module.SAM3_CONF = args.sam3_conf
    if args.sam3_pos_conf is not None:
        module.SAM3_POS_CONF = args.sam3_pos_conf
    if args.pt_conf is not None:
        module.PT_CONF_THRES = args.pt_conf
    if args.map:
        mapping = {}
        for item in args.map:
            if "=" not in item:
                raise ValueError(f"--map 格式应为 类别=Prompt，收到：{item}")
            key, value = item.split("=", 1)
            key = key.strip()
            prompts = [p.strip() for p in value.split("|") if p.strip()]
            if not key or not prompts:
                raise ValueError(f"--map 格式应为 类别=Prompt，收到：{item}")
            mapping.setdefault(key, [])
            for prompt in prompts:
                if prompt not in mapping[key]:
                    mapping[key].append(prompt)
        module.PT_CLASS_TO_PROMPT = mapping
    if args.buckets:
        module.PROCESS_BUCKETS = [b.strip() for b in args.buckets.split(",") if b.strip()]
    if args.link_mode:
        module.LINK_MODE = args.link_mode
    if args.json_shapes:
        module.JSON_SHAPES = args.json_shapes

    finalize()
    return args


def finalize():
    """校验参数，并让相互关联的阈值保持一致（每个进程只调用一次）。"""
    import sys

    module = sys.modules[__name__]

    if not module.TEXT_PROMPTS:
        raise ValueError("TEXT_PROMPTS 不能为空（--prompt / --prompts）")

    for name in ("SAM3_CONF", "SAM3_POS_CONF", "PT_CONF_THRES"):
        value = getattr(module, name)
        if not 0.0 <= float(value) <= 1.0:
            raise ValueError(f"{name} 必须在 0~1 之间，收到 {value}")

    # SAM3：NEG 默认等于推理阈值，且不低于推理阈值；POS 不低于 NEG
    neg = module.SAM3_NEG_CONF if module.SAM3_NEG_CONF is not None else module.SAM3_CONF
    module.SAM3_NEG_CONF = max(float(neg), float(module.SAM3_CONF))
    module.SAM3_POS_CONF = max(float(module.SAM3_POS_CONF), module.SAM3_NEG_CONF)

    # pt：缓存下限不高于判定阈值
    module.PT_CACHE_CONF = min(float(module.PT_CACHE_CONF), float(module.PT_CONF_THRES))


def describe():
    """返回生效参数的文字说明，各阶段启动时打印，便于核对。"""
    import sys

    m = sys.modules[__name__]
    source = f"--image-dir {m.IMAGE_DIR}" if m.IMAGE_DIR else f"{m.DATA_ROOT}/{m.BATCH_DATE}"
    out = str(m.OUT_DIR) if m.OUT_DIR else f"{m.OUTPUT_ROOT}/{{批次名}}"
    if m.SAM3_DIR:
        sam3 = str(m.SAM3_DIR)
    elif m.OUT_DIR:
        sam3 = str(Path(m.OUT_DIR).expanduser().resolve().parent / "sam3")
    else:
        sam3 = "（默认：out-dir 父目录/sam3）"
    return [
        f"输入图像：{source}",
        f"任务输出：{out}",
        f"SAM3 共享目录：{sam3}",
        f"SAM3 Prompt：{m.TEXT_PROMPTS}",
        f"SAM3 阈值：推理/候选 {m.SAM3_CONF:g}/{m.SAM3_NEG_CONF:g}，确信 {m.SAM3_POS_CONF:g}",
        f"pt 阈值：{m.PT_CONF_THRES:g}（缓存下限 {m.PT_CACHE_CONF:g}）",
    ]
