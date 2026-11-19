"""训练入口辅助函数的测试.

覆盖两件夜间协议依赖的事:
    1. `--resume latest` 取最新检查点;
    2. 检查点轮转只保留最近 N 个.
"""

from __future__ import annotations

from pathlib import Path

import pytest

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
