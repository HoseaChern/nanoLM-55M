"""无人值守的一夜: 训练 -> 收集数据 -> 可选关机.

为什么单独做一个入口:
    `scripts/train.py` 只负责训练, 关机与数据收集属于会话层的行为. 把三者
    分开, 训练脚本可以在交互环境里单独运行, 而本脚本只负责"跑完一夜之后
    做什么", 两者的失败模式互不干扰.

一次完整流程:
    1. 记录开跑前的最后一步 (从 out/log.jsonl 读取);
    2. 以子进程启动训练, 参数原样透传;
    3. 训练成功结束后, 用 `tools/summarize_run.py` 汇总本段日志;
    4. 用 `tools/nightly_report.py` 追加一行到 experiments/logs/nightly.md;
    5. 若给了 --shutdown 且训练成功, 倒计时后关机.

安全约束:
    - 只有子进程返回 0 才收集与关机; Ctrl-C 或 OOM 都不会触发关机;
    - 关机前有倒计时, 按 Ctrl-C 可取消;
    - 设置环境变量 NIGHTLY_DRY_RUN=1 时跳过关机, 用于演练流程.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import date
from pathlib import Path


def last_step(log_path: Path) -> int:
    """返回日志中最大的 step; 文件不存在或为空时返回 0."""
    if not log_path.exists():
        return 0
    maximum = 0
    with log_path.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            maximum = max(maximum, int(record["step"]))
    return maximum


def resolve_resume(value: str, out_dir: Path) -> str | None:
    """把 --resume 的取值规范化.

    'auto' 表示: out/ 里有检查点就续训, 没有就从零开始. 夜间脚本默认用 auto,
    这样第一夜与后续夜可以使用同一条命令.
    """
    if value == "none":
        return None
    if value != "auto":
        return value
    return "latest" if list(out_dir.glob("ckpt_*.pt")) else None


def build_train_command(args: argparse.Namespace, resume: str | None) -> list[str]:
    """拼出训练子进程的命令行."""
    command = [
        sys.executable,
        "-m",
        "scripts.train",
        "--model-config",
        str(args.model_config),
        "--train-config",
        str(args.train_config),
        "--out",
        str(args.out),
        "--max-steps",
        str(args.max_steps),
        "--checkpoint-every",
        str(args.checkpoint_every),
        "--log-every",
        str(args.log_every),
        "--eval-every",
        str(args.eval_every),
    ]
    if resume is not None:
        command += ["--resume", resume]
    return command


def should_shutdown(returncode: int, end_step: int, target_step: int) -> bool:
    """只有训练成功且到达目标步数才关机.

    中断或提前退出时保留机器, 便于查看日志与检查点.
    """
    return returncode == 0 and end_step >= target_step


def collect(args: argparse.Namespace, start_step: int, end_step: int) -> None:
    """汇总本段日志并追加每夜记录."""
    if end_step <= start_step:
        print("本段没有新的训练步, 跳过数据收集")
        return

    summary_path = Path("experiments/run") / f"nightly_{args.date}_{start_step + 1}-{end_step}.json"
    summary_command = [
        sys.executable,
        "-m",
        "tools.summarize_run",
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
    subprocess.run(summary_command, check=True)

    report_command = [
        sys.executable,
        "-m",
        "tools.nightly_report",
        "--log",
        str(args.out / "log.jsonl"),
        "--from-step",
        str(start_step + 1),
        "--to-step",
        str(end_step),
        "--date",
        args.date,
        "--append",
    ]
    if args.note:
        report_command += ["--note", args.note]
    subprocess.run(report_command, check=True)


def poweroff(countdown: int) -> bool:
    """倒计时后关机; 返回是否真的执行了关机命令."""
    if os.environ.get("NIGHTLY_DRY_RUN") == "1":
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="训练一夜, 自动收集数据, 可选关机")
    parser.add_argument("--max-steps", type=int, required=True)
    parser.add_argument("--resume", default="auto", help="auto / none / latest / 具体路径")
    parser.add_argument("--out", type=Path, default=Path("out"))
    parser.add_argument("--model-config", type=Path, default=Path("configs/model_55m.yaml"))
    parser.add_argument("--train-config", type=Path, default=Path("configs/train_wsd.yaml"))
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--eval-every", type=int, default=2000)
    parser.add_argument("--summary-skip", type=int, default=20, help="汇总时丢弃的预热步数")
    parser.add_argument("--date", default=date.today().isoformat())
    parser.add_argument("--note", default="")
    parser.add_argument("--shutdown", action="store_true", help="训练成功后关机")
    parser.add_argument("--shutdown-countdown", type=int, default=10)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    resume = resolve_resume(args.resume, args.out)
    start_step = last_step(args.out / "log.jsonl")

    print(f"开跑前最后一步: {start_step}; 目标 {args.max_steps}; resume={resume}")
    command = build_train_command(args, resume)
    print("训练命令:", " ".join(command), flush=True)

    # 子进程继承终端; Ctrl-C 会同时送达本进程与训练进程
    returncode = subprocess.call(command)
    end_step = last_step(args.out / "log.jsonl")

    if returncode != 0:
        print(f"训练以退出码 {returncode} 结束, 不收集数据也不关机")
        return returncode

    collect(args, start_step, end_step)

    if args.shutdown:
        if should_shutdown(returncode, end_step, args.max_steps):
            poweroff(args.shutdown_countdown)
        else:
            print(f"未到达目标步数 ({end_step} < {args.max_steps}), 跳过关机")

    return 0


if __name__ == "__main__":
    sys.exit(main())
