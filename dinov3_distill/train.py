"""DINOv3 -> YOLOv8-Seg 蒸馏训练入口。

对照组 (同超参, 无蒸馏):
  python -m dinov3_distill.train --data xxx.yaml --name baseline --baseline
蒸馏 Round 1 (P4 全图 cosine):
  python -m dinov3_distill.train --data xxx.yaml --name kd_p4 --fg-weight 0
蒸馏 Round 2 (前景加权 + Gram):
  python -m dinov3_distill.train --data xxx.yaml --name kd_p4_fg_gram --fg-weight 0.6 --gram-weight 1.0
"""
import argparse

from ultralytics.models.yolo.segment import SegmentationTrainer

from .trainer import DEFAULT_DISTILL, DinoV3DistillSegTrainer


def parse_args():
    p = argparse.ArgumentParser()
    # Ultralytics
    p.add_argument("--data", required=True)
    p.add_argument("--model", default="yolov8s-seg.pt")
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--project", default="runs/dinov3_distill")
    p.add_argument("--name", default="exp")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fraction", type=float, default=1.0)
    p.add_argument("--mosaic", type=float, default=0.5)
    p.add_argument("--close-mosaic", type=int, default=15)
    p.add_argument("--hsv-s", type=float, default=0.4)
    p.add_argument("--hsv-v", type=float, default=0.25)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--baseline", action="store_true", help="不加载教师, 作为同超参对照组")
    # Distill
    p.add_argument("--teacher-weights", default=DEFAULT_DISTILL["teacher_weights"])
    p.add_argument("--teacher-layer", type=int, default=DEFAULT_DISTILL["teacher_layer"])
    p.add_argument("--student-layer", type=int, default=DEFAULT_DISTILL["student_layer"])
    p.add_argument("--kd-lambda", type=float, default=DEFAULT_DISTILL["kd_lambda"])
    p.add_argument("--kd-decay-start", type=float, default=DEFAULT_DISTILL["kd_decay_start"])
    p.add_argument("--fg-weight", type=float, default=DEFAULT_DISTILL["fg_weight"])
    p.add_argument("--fg-dilate", type=int, default=DEFAULT_DISTILL["fg_dilate"])
    p.add_argument("--gram-weight", type=float, default=DEFAULT_DISTILL["gram_weight"])
    return p.parse_args()


def main():
    a = parse_args()
    overrides = dict(
        model=a.model, data=a.data, epochs=a.epochs, batch=a.batch, imgsz=a.imgsz, device=a.device,
        workers=a.workers, project=a.project, name=a.name, seed=a.seed, fraction=a.fraction,
        mosaic=a.mosaic, close_mosaic=a.close_mosaic, hsv_s=a.hsv_s, hsv_v=a.hsv_v, bgr=0.0,
        resume=a.resume, plots=not a.no_plots,
    )
    if a.baseline:
        SegmentationTrainer(overrides=overrides).train()
        return
    distill = dict(
        teacher_weights=a.teacher_weights, teacher_layer=a.teacher_layer, student_layer=a.student_layer,
        kd_lambda=a.kd_lambda, kd_decay_start=a.kd_decay_start, fg_weight=a.fg_weight,
        fg_dilate=a.fg_dilate, gram_weight=a.gram_weight,
    )
    DinoV3DistillSegTrainer(overrides=overrides, distill=distill).train()


if __name__ == "__main__":
    main()
