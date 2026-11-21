"""训练入口辅助函数的测试.

覆盖两件夜间协议依赖的事:
    1. `--resume latest` 取最新检查点;
    2. 检查点轮转只保留最近 N 个.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts import train as train_module
from scripts.train import resolve_resume, rotate_checkpoints


def touch_checkpoints(directory: Path, steps: list[int]) -> None:
    for step in steps:
        (directory / f"ckpt_{step:07d}.pt").touch()


def test_resolve_resume_latest_picks_largest_step(tmp_path: Path) -> None:
    touch_checkpoints(tmp_path, [250, 500, 750])

    resolved = resolve_resume("latest", tmp_path)

    assert resolved is not None
    assert resolved.name == "ckpt_0000750.pt"


def test_resolve_resume_none_returns_none(tmp_path: Path) -> None:
    assert resolve_resume(None, tmp_path) is None


def test_resolve_resume_explicit_path_passthrough(tmp_path: Path) -> None:
    path = tmp_path / "ckpt_0000250.pt"
    path.touch()
    assert resolve_resume(str(path), tmp_path) == path


def test_resolve_resume_latest_without_checkpoints(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        resolve_resume("latest", tmp_path)


def test_rotate_checkpoints_keeps_newest(tmp_path: Path) -> None:
    touch_checkpoints(tmp_path, [250, 500, 750, 1000, 1250])

    rotate_checkpoints(tmp_path, keep=3)

    remaining = sorted(path.name for path in tmp_path.glob("ckpt_*.pt"))
    assert remaining == ["ckpt_0000750.pt", "ckpt_0001000.pt", "ckpt_0001250.pt"]


def test_poweroff_dry_run(monkeypatch: pytest.MonkeyPatch) -> None:
    """SHUTDOWN_DRY_RUN=1 时不执行 systemctl."""
    calls: list[list[str]] = []
    monkeypatch.setenv("SHUTDOWN_DRY_RUN", "1")
    monkeypatch.setattr(train_module.subprocess, "run", lambda *args, **kwargs: calls.append(list(args[0])))

    assert train_module.poweroff(countdown=1) is False
    assert calls == []


def test_poweroff_executes_systemctl(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    monkeypatch.delenv("SHUTDOWN_DRY_RUN", raising=False)
    monkeypatch.setattr(train_module.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(train_module.subprocess, "run", lambda *args, **kwargs: calls.append(list(args[0])))

    assert train_module.poweroff(countdown=2) is True
    assert calls == [["systemctl", "poweroff"]]


def test_collect_session_calls_both_tools(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """训练结束后依次调用汇总与记录工具, 并把区间传进去."""
    args = train_module.parse_args(["--max-steps", "10", "--out", str(tmp_path)])
    calls: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(train_module, "summarize_run_main", lambda argv: calls.append(("summary", list(argv))))
    monkeypatch.setattr(train_module, "nightly_report_main", lambda argv: calls.append(("report", list(argv))))

    train_module.collect_session(args, start_step=0, end_step=10)

    assert [name for name, _ in calls] == ["summary", "report"]
    summary_argv = calls[0][1]
    assert summary_argv[summary_argv.index("--from-step") + 1] == "1"
    assert summary_argv[summary_argv.index("--to-step") + 1] == "10"
    assert "--append" in calls[1][1]


def test_collect_session_skips_without_progress(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    args = train_module.parse_args(["--max-steps", "10", "--out", str(tmp_path)])
    calls: list[str] = []
    monkeypatch.setattr(train_module, "summarize_run_main", lambda argv: calls.append("summary"))
    monkeypatch.setattr(train_module, "nightly_report_main", lambda argv: calls.append("report"))

    train_module.collect_session(args, start_step=10, end_step=10)

    assert calls == []


def test_needs_final_checkpoint() -> None:
    """目标步数落在检查点边界上时不重复保存."""
    assert train_module.needs_final_checkpoint(15274, 250)
    assert not train_module.needs_final_checkpoint(15250, 250)
    assert not train_module.needs_final_checkpoint(10, 0)
