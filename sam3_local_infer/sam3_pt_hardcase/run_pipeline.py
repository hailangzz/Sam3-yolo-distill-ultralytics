#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SAM3 + 本地 pt 模型 共同推理 -> pt 模型 hardcase 样本集（一键入口）

三个阶段各自独立缓存，可单独运行，也可由本入口依次以子进程运行
（子进程之间显存完全释放；pt 阶段还能使用另一份 ultralytics）：

    stage1_sam3.py     SAM3 一次推理拿到 TEXT_PROMPTS 全部目标 + 目标信息文件
    stage2_pt.py       本地 pt 模型推理同一批图像
    stage3_compare.py  比对、筛选 hardcase、导出图像 + X-AnyLabeling JSON + 清单

常用：
    # 全流程
    python run_pipeline.py --batch date_20261204 --pt-model /path/to/wire.pt

    # 冒烟测试：每个预测桶抽 20 张
    python run_pipeline.py --pt-model /path/to/wire.pt --limit-per-bucket 20

    # 只重新比对（改了 hc_config.py 里的阈值，不需要重新推理）
    python run_pipeline.py --stages compare --pt-model /path/to/wire.pt

    # pt 模型来自另一份 ultralytics fork
    python run_pipeline.py --pt-model best.pt --pt-root "/data/database/ultralytics（另一个复件）"

    # 多 Prompt / 多类别模型；一个 pt 类别可对应多个 Prompt
    python run_pipeline.py --prompts "rug or carpet" person \
        --map carpet="rug or carpet" --map person=person --pt-model carpet.pt

    # SAM3 推全部目标，hardcase 只比对 wire 对应的 Prompt
    python run_pipeline.py --stages compare --map wire="Cables or wires on the ground" \
        --prompts ... --pt-model wire.pt

    # 任意图像文件夹 + 命令行指定 Prompt / SAM3 阈值 / pt 阈值
    # SAM3 默认写到 out-dir 父目录/sam3/，多个 pt 任务（不同 --out-dir）可共用
    python run_pipeline.py --image-dir /path/to/images --out-dir /path/to/total_hard_case/wire_segment \
        --prompts wires --map wire=wires --sam3-conf 0.3 --pt-conf 0.4 --pt-model /path/to/wire.pt

所有配置见 hc_config.py；命令行参数会覆盖其中对应项。
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

STAGES = {
    "sam3": HERE / "stage1_sam3.py",
    "pt": HERE / "stage2_pt.py",
    "compare": HERE / "stage3_compare.py",
}


def main():
    parser = argparse.ArgumentParser(
        add_help=True,
        description="SAM3 + pt 共同推理 hardcase 挖掘（其余参数见 hc_config.apply_cli）",
    )
    parser.add_argument(
        "--stages",
        default="sam3,pt,compare",
        help="要运行的阶段，逗号分隔，可选 sam3,pt,compare（默认全部）",
    )
    args, forwarded = parser.parse_known_args()

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = [s for s in stages if s not in STAGES]
    if unknown:
        parser.error(f"未知阶段：{unknown}，可选：{list(STAGES)}")

    for stage in stages:
        print(f"\n{'=' * 20} 运行阶段：{stage} {'=' * 20}", flush=True)
        started = time.time()
        code = subprocess.call([sys.executable, str(STAGES[stage]), *forwarded])
        if code != 0:
            print(f"阶段 {stage} 失败（退出码 {code}），流程中止。", flush=True)
            sys.exit(code)
        print(f"阶段 {stage} 完成，用时 {time.time() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
