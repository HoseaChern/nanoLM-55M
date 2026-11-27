"""训练入口: 装配配置、数据、模型与训练循环.

用法见 README 4.4 节. 本文件只做装配, 不包含模型或训练步的实现.

注意文件头的环境变量: CUBLAS 的 workspace 配置只在 CUDA 上下文创建之前生效,
因此必须在 import torch 之前写入. 这也是本文件有几处 noqa 的原因.
"""

from __future__ import annotations

import os

# 先写环境变量, 再导入 torch (顺序不可交换)
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
# 允许分配器使用可扩展段, 降低长序列 + 大词表下的显存碎片
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# ruff: noqa: E402
import argparse
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import torch

from nanolm.data.blocks import TokenBlocks
from nanolm.models.gpt import GPT, ModelConfig
from nanolm.train.checkpoint import (
    CHECKPOINT_GLOB,
    KEEP_LAST_CHECKPOINTS,
    checkpoint_path,
    configure_determinism,
    data_manifest,
    load_checkpoint,
    save_checkpoint,
)
from nanolm.train.config import TrainConfig
from nanolm.train.loop import Trainer, TrainState
from nanolm.train.optimizer import build_optimizer
from nanolm.train.scheduler import build_scheduler
from tools.nightly_report import main as nightly_report_main
from tools.summarize_run import main as summarize_run_main

# 命令行默认值 (设计说明 6 节、7 节与复现步骤 §5). 集中在此, 避免散落在参数定义里.
DEFAULT_CHECKPOINT_EVERY = 250
# 开发期默认 20; 正式训练显式传 200 (复现步骤 §5)
DEFAULT_LOG_EVERY = 20
# 默认关闭; 正式训练显式传 2000
DEFAULT_EVAL_EVERY = 0
DEFAULT_EVAL_BATCH_SIZE = 8
DEFAULT_EVAL_BATCHES = 200
DEFAULT_SUMMARY_SKIP = 20
DEFAULT_SHUTDOWN_COUNTDOWN = 10
# Ctrl-C 的退出码: 128 + SIGINT(2), 便于脚本区分"被中断"与"出错"
EXIT_INTERRUPTED = 130


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练 55 M 参数 GPT")
    parser.add_argument("--model-config", type=Path, default=Path("configs/model_55m.yaml"))
    parser.add_argument("--train-config", type=Path, default=Path("configs/train_wsd.yaml"))
    parser.add_argument("--data", type=Path, default=Path("data/tokens"))
    parser.add_argument("--out", type=Path, default=Path("out"))
    parser.add_argument("--max-steps", type=int, default=None, help="总步数上限; 默认按 tokens_target 换算")
    parser.add_argument("--resume", default=None, help="检查点路径, 或 'latest' 表示 out/ 下最新的检查点")
    parser.add_argument("--checkpoint-every", type=int, default=DEFAULT_CHECKPOINT_EVERY)
    parser.add_argument("--log-every", type=int, default=DEFAULT_LOG_EVERY)
    parser.add_argument("--eval-every", type=int, default=DEFAULT_EVAL_EVERY, help="每 N 步计算验证损失; 0 表示关闭")
    parser.add_argument("--eval-batch-size", type=int, default=DEFAULT_EVAL_BATCH_SIZE)
    parser.add_argument("--eval-batches", type=int, default=DEFAULT_EVAL_BATCHES, help="每次评估只取前 N 个验证批")
    parser.add_argument("--compile", action="store_true", help="用 torch.compile 包装模型")
    parser.add_argument("--collect", action="store_true", help="训练正常结束后汇总本段日志并追加每夜记录")
    parser.add_argument("--shutdown", action="store_true", help="训练正常结束后关机(隐含 --collect)")
    parser.add_argument("--shutdown-countdown", type=int, default=DEFAULT_SHUTDOWN_COUNTDOWN)
    parser.add_argument("--summary-skip", type=int, default=DEFAULT_SUMMARY_SKIP, help="汇总时丢弃的预热步数")
    parser.add_argument("--note", default="", help="写入每夜记录的备注")
    return parser.parse_args(argv)


def resolve_resume(value: str | None, out_dir: Path) -> Path | None:
    """把 --resume 的取值解析为具体路径.

    支持 'latest': 取 out/ 下步数最大的 ckpt_*.pt. 这样无需额外维护 last.pt,
    也就不会出现"副本与轮转文件不一致"的问题.
    """
    if value is None:
        return None
    if value != "latest":
        return Path(value)

    candidates = sorted(out_dir.glob(CHECKPOINT_GLOB))
    if not candidates:
        raise SystemExit(f"{out_dir} 下没有 ckpt_*.pt")
    return candidates[-1]


def rotate_checkpoints(out_dir: Path, keep: int = KEEP_LAST_CHECKPOINTS) -> None:
    """只保留最近 keep 个检查点, 按文件名中的步数排序."""
    checkpoints = sorted(out_dir.glob(CHECKPOINT_GLOB))
    for stale in checkpoints[:-keep]:
        stale.unlink()


def needs_final_checkpoint(step: int, every: int) -> bool:
    """目标步数不是检查点周期的整数倍时, 退出前是否补存一份.

    最后一夜的目标步数由 token 预算换算 (例如 15,274), 不必是 250 的倍数;
    若不补存, 循环最后若干步的权重不会落盘.
    """
    return every > 0 and step % every != 0


def collect_session(args: argparse.Namespace, start_step: int, end_step: int) -> None:
    """汇总本段日志并追加每夜记录.

    两个工具都以模块入口调用, 与手动执行 `python -m tools.<name>` 等价;
    汇总文件写到 experiments/run, 记录行追加到 experiments/logs/m4/nightly.md.
    """
    if end_step <= start_step:
        print("本段没有新的训练步, 跳过数据收集")
        return

    day = date.today().isoformat()
    summary_path = Path("experiments/run") / f"nightly_{day}_{start_step + 1}-{end_step}.json"
    summarize_run_main(
        [
            "--log",
            str(args.out / "log.jsonl"),
            "--from-step",
            str(start_step + 1),
            "--to-step",
            str(end_step),
            "--out",
            str(summary_path),
            "--skip",
            str(args.summary_skip),
        ]
    )
    report_args = [
        "--log",
        str(args.out / "log.jsonl"),
        "--from-step",
        str(start_step + 1),
        "--to-step",
        str(end_step),
        "--date",
        day,
        "--append",
    ]
    if args.note:
        report_args += ["--note", args.note]
    nightly_report_main(report_args)


def poweroff(countdown: int) -> bool:
    """倒计时后关机; 返回是否真的执行了关机命令.

    环境变量 SHUTDOWN_DRY_RUN=1 时只打印, 用于演练.
    """
    if os.environ.get("SHUTDOWN_DRY_RUN") == "1":
        print("[dry-run] 跳过关机")
        return False

    print(f"{countdown} 秒后关机, 按 Ctrl-C 取消")
    try:
        for remaining in range(countdown, 0, -1):
            print(f"  {remaining} ...", flush=True)
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n已取消关机")
        return False

    print("执行 systemctl poweroff")
    subprocess.run(["systemctl", "poweroff"], check=False)
    return True


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_config = ModelConfig.from_yaml(args.model_config)
    train_config = TrainConfig.from_yaml(args.train_config)
    if train_config.context_length != model_config.context_length:
        raise SystemExit("训练配置的 context_length 必须等于模型配置的 context_length")

    # 确定性必须在构造模型之前开启, 否则初始化已经消耗了随机数
    configure_determinism(train_config.seed)

    data = TokenBlocks(args.data, split="train", seed=train_config.seed)
    total_steps = train_config.total_steps()
    max_steps = args.max_steps if args.max_steps is not None else total_steps

    model = GPT(model_config).to(device)
    optimizer = build_optimizer(model, train_config)
    scheduler = build_scheduler(
        optimizer,
        total_steps=total_steps,
        warmup_steps=train_config.warmup_steps,
        decay_ratio=train_config.decay_ratio,
        final_ratio=train_config.lr_final_ratio,
    )
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        data=data,
        config=train_config,
        device=device,
        log_path=args.out / "log.jsonl",
    )

    resume_path = resolve_resume(args.resume, args.out)
    if resume_path is not None:
        restored = load_checkpoint(
            resume_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            model_config=model_config,
            train_config=train_config,
        )
        trainer.state = TrainState(
            global_step=restored["global_step"],
            blocks_seen=restored["blocks_seen"],
        )
        print(f"恢复自 {resume_path}: step={trainer.state.global_step}, blocks_seen={trainer.state.blocks_seen}")

    if args.compile:
        trainer.model = torch.compile(trainer.model)

    manifest = data_manifest(args.data)
    val_data = TokenBlocks(args.data, split="val") if args.eval_every else None

    params = sum(parameter.numel() for parameter in model.parameters())
    print(f"设备 {device} | 参数 {params:,} | 有效 batch {train_config.tokens_per_step:,} token/步")
    print(f"总步数 {total_steps:,} | 本次运行至 {max_steps:,} 步")

    if trainer.state.global_step >= max_steps:
        print("已完成目标步数, 无需训练.")
        return 0

    start_step = trainer.state.global_step
    try:
        while trainer.state.global_step < max_steps:
            metrics = trainer.step()

            if metrics["step"] % args.log_every == 0:
                print(
                    f"step {metrics['step']:>6} | loss {metrics['loss']:.4f} | "
                    f"lr {metrics['lr']:.2e} | grad {metrics['grad_norm']:.2f} | "
                    f"{metrics['tokens_per_s']:.0f} tok/s"
                )

            if val_data is not None and metrics["step"] % args.eval_every == 0:
                evaluation = trainer.evaluate(val_data, args.eval_batch_size, args.eval_batches)
                print(
                    f"step {metrics['step']:>6} | val_loss {evaluation['val_loss']:.4f} "
                    f"({evaluation['val_bits_per_token']:.3f} bit/token)"
                )
                trainer.append_log({"step": metrics["step"], **evaluation})

            if metrics["step"] % args.checkpoint_every == 0:
                save_checkpoint(
                    checkpoint_path(args.out, metrics["step"]),
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    global_step=trainer.state.global_step,
                    blocks_seen=trainer.state.blocks_seen,
                    model_config=model_config,
                    train_config=train_config,
                    data_meta=manifest,
                )
                rotate_checkpoints(args.out)
    except KeyboardInterrupt:
        print("\n训练被中断; 最近检查点仍可用, 不执行收集与关机.")
        return EXIT_INTERRUPTED

    end_step = trainer.state.global_step

    # 目标步数不是检查点周期的整数倍时, 补存一份, 使最终权重落盘
    if end_step > start_step and needs_final_checkpoint(end_step, args.checkpoint_every):
        save_checkpoint(
            checkpoint_path(args.out, end_step),
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            global_step=trainer.state.global_step,
            blocks_seen=trainer.state.blocks_seen,
            model_config=model_config,
            train_config=train_config,
            data_meta=manifest,
        )
        rotate_checkpoints(args.out)

    print(f"训练结束: step={end_step}, blocks_seen={trainer.state.blocks_seen}")

    if args.collect or args.shutdown:
        collect_session(args, start_step, end_step)

    if args.shutdown:
        if end_step >= max_steps:
            poweroff(args.shutdown_countdown)
        else:
            print(f"未到达目标步数 ({end_step} < {max_steps}), 跳过关机")

    return 0


if __name__ == "__main__":
    sys.exit(main())
