"""无人值守脚本的单元测试.

覆盖:
    1. 从日志读取最后一步;
    2. --resume 的 auto 解析;
    3. 训练命令的拼装;
    4. 关机判据(成功且到达目标);
    5. 关机流程的 dry-run 与真实调用路径 (不真的关机).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts import nightly


def write_log(path: Path, steps: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for step in steps:
            handle.write(json.dumps({"step": step, "step_time_s": 1.0, "tokens_per_s": 1000.0}) + "\n")


def test_last_step_missing_and_existing(tmp_path: Path) -> None:
    log = tmp_path / "log.jsonl"
    assert nightly.last_step(log) == 0

    write_log(log, [1, 2, 7])
    assert nightly.last_step(log) == 7


def test_resolve_resume_auto(tmp_path: Path) -> None:
    assert nightly.resolve_resume("auto", tmp_path) is None

    (tmp_path / "ckpt_0000250.pt").touch()
    assert nightly.resolve_resume("auto", tmp_path) == "latest"
    assert nightly.resolve_resume("none", tmp_path) is None
    assert nightly.resolve_resume("ckpt_0000250.pt", tmp_path) == "ckpt_0000250.pt"


def test_build_train_command() -> None:
    args = nightly.parse_args(["--max-steps", "6000", "--out", "out"])

    command = nightly.build_train_command(args, resume="latest")

    assert command[:3] == [nightly.sys.executable, "-m", "scripts.train"]
    assert "--max-steps" in command
    assert command[command.index("--max-steps") + 1] == "6000"
    assert command[-2:] == ["--resume", "latest"]


def test_build_train_command_without_resume() -> None:
    args = nightly.parse_args(["--max-steps", "10"])
    command = nightly.build_train_command(args, resume=None)
    assert "--resume" not in command


def test_should_shutdown_only_on_success_and_completion() -> None:
    assert nightly.should_shutdown(0, 6000, 6000)
    assert not nightly.should_shutdown(1, 6000, 6000)
    assert not nightly.should_shutdown(0, 5999, 6000)


def test_poweroff_dry_run(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.setenv("NIGHTLY_DRY_RUN", "1")
    monkeypatch.setattr(nightly.subprocess, "run", lambda *args, **kwargs: calls.append(list(args[0])))

    executed = nightly.poweroff(countdown=1)

    assert executed is False
    assert calls == []


def test_poweroff_executes_systemctl(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.delenv("NIGHTLY_DRY_RUN", raising=False)
    monkeypatch.setattr(nightly.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(nightly.subprocess, "run", lambda *args, **kwargs: calls.append(list(args[0])))

    executed = nightly.poweroff(countdown=2)

    assert executed is True
    assert calls == [["systemctl", "poweroff"]]
