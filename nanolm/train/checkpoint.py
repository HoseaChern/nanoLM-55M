"""检查点: 七项状态、确定性设置与原子写入.

状态清单 (设计说明 7 节):
    1. model.state_dict()            权重与缓冲区
    2. optimizer.state_dict()        Adam 一阶、二阶矩
    3. scheduler.state_dict()        last_epoch (WSD 曲线由它唯一确定)
    4. blocks_seen                   数据位置
    5. global_step                   调度与日志
    6. RNG 状态                      random / numpy / torch / cuda
    7. 配置与数据指纹                model_config / train_config / 哈希

确定性:
    仅保存状态不足以做到逐位复现, 还需要固定算子实现. `configure_determinism`
    设置 PyTorch 的确定性算法与 cuDNN 行为; CUBLAS 的 workspace 配置必须在
    创建 CUDA 上下文之前写入环境变量, 因此由入口脚本在 import torch 之前设置
    (见 scripts/train.py 文件头).

原子写入:
    先写同目录的 .tmp 文件, 再用 os.replace 原子替换. 断电或 kill 时只会留下
    .tmp, 不会破坏已有的检查点.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR

from nanolm.models.gpt import ModelConfig
from nanolm.train.config import TrainConfig

# 检查点的命名与轮转策略 (设计说明 7 节). 步数补零到固定宽度, 使文件名的
# 字典序与步数顺序一致; 轮转份数决定可回退的深度.
CHECKPOINT_GLOB = "ckpt_*.pt"
CHECKPOINT_STEP_WIDTH = 7
KEEP_LAST_CHECKPOINTS = 3
# 计算文件哈希时的分块大小: 1 MiB, 兼顾系统调用次数与内存占用
SHA256_CHUNK_BYTES = 1 << 20


def checkpoint_path(out_dir: Path, step: int) -> Path:
    """按统一定名规则返回检查点路径."""
    return Path(out_dir) / f"ckpt_{step:0{CHECKPOINT_STEP_WIDTH}d}.pt"


def configure_determinism(seed: int) -> None:
    """固定随机源并开启确定性算子.

    该函数应在构造模型之前调用; 同一种子下, 两次运行的初始化与数据顺序相同.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False


def _sha256_file(path: Path, chunk_bytes: int = SHA256_CHUNK_BYTES) -> str:
    """分块计算文件哈希, 避免把 1.9 GB 的训练流读入内存."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


def data_manifest(data_root: Path) -> dict[str, Any]:
    """数据指纹: 由 stats.json 与块序文件决定, 恢复时用于核对数据未被替换."""
    data_root = Path(data_root)
    stats = json.loads((data_root / "stats.json").read_text(encoding="utf-8"))
    return {
        "stats_sha256": _sha256_file(data_root / "stats.json"),
        "block_order_sha256": _sha256_file(data_root / "block_order.npy"),
        "parquet_sha256": stats["parquet_sha256"],
        "tokenizer_sha256": stats["tokenizer_sha256"],
        "train_blocks": stats["train_blocks"],
        "block_size": stats["block_size"],
    }


def _rng_state() -> dict[str, Any]:
    """收集四个随机源的状态."""
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: LambdaLR,
    global_step: int,
    blocks_seen: int,
    model_config: ModelConfig,
    train_config: TrainConfig,
    data_meta: dict[str, Any],
) -> None:
    """保存完整训练状态到 path, 采用原子替换."""
    path = Path(path)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "global_step": global_step,
        "blocks_seen": blocks_seen,
        "rng": _rng_state(),
        "meta": {
            "model_config": asdict(model_config),
            "train_config": asdict(train_config),
            "data": data_meta,
            "torch": torch.__version__,
            "lr": optimizer.param_groups[0]["lr"],
        },
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_checkpoint(
    path: Path,
    *,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: LambdaLR,
    model_config: ModelConfig,
    train_config: TrainConfig,
) -> dict[str, Any]:
    """恢复状态并返回 global_step / blocks_seen / meta.

    恢复前核对配置: 若用不同的结构或配方恢复, 参数形状可能恰好兼容, 但训练
    语义已改变, 这类错误必须显式拒绝.
    """
    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    meta = payload["meta"]

    if meta["model_config"] != asdict(model_config):
        raise ValueError("检查点的模型配置与当前配置不一致")
    if meta["train_config"] != asdict(train_config):
        raise ValueError("检查点的训练配置与当前配置不一致")

    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    _restore_rng_state(payload["rng"])

    return {
        "global_step": int(payload["global_step"]),
        "blocks_seen": int(payload["blocks_seen"]),
        "meta": meta,
    }
