"""从检查点加载模型.

检查点由 `nanolm/train/checkpoint.py` 写出, meta 中含模型配置与训练配置.
加载时核对模型配置, 避免用不同结构解释同一份权重.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from nanolm.models.gpt import GPT, ModelConfig
from nanolm.train.checkpoint import CHECKPOINT_GLOB


def resolve_checkpoint(value: str, out_dir: Path) -> Path:
    """把 'latest' 解析为 out/ 下步数最大的检查点; 其余按路径处理."""
    if value != "latest":
        path = Path(value)
        if not path.exists():
            raise SystemExit(f"找不到检查点 {path}")
        return path

    candidates = sorted(Path(out_dir).glob(CHECKPOINT_GLOB))
    if not candidates:
        raise SystemExit(f"{out_dir} 下没有检查点")
    return candidates[-1]


def load_model(checkpoint_path: Path, config: ModelConfig, device: torch.device) -> tuple[GPT, dict[str, Any]]:
    """加载权重并返回模型与检查点元信息."""
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    recorded = payload["meta"]["model_config"]
    if recorded != asdict(config):
        raise SystemExit(f"检查点的模型配置与 {config} 不一致")

    model = GPT(config).to(device)
    model.load_state_dict(payload["model"])
    model.eval()
    return model, {
        "path": str(checkpoint_path),
        "global_step": int(payload["global_step"]),
        "blocks_seen": int(payload["blocks_seen"]),
    }
