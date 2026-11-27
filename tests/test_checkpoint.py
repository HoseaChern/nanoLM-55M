"""检查点与逐位续训的单元测试, 对应复现步骤 §4.

验收标准 (设计说明 7 节): 50 步不间断运行, 与"第 25 步保存后重建进程再恢复、
继续 25 步"的运行, 参数与优化器状态逐位一致.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from nanolm.data.blocks import TokenBlocks
from nanolm.models.gpt import GPT, ModelConfig
from nanolm.train.checkpoint import (
    configure_determinism,
    data_manifest,
    load_checkpoint,
    save_checkpoint,
)
from nanolm.train.config import TrainConfig
from nanolm.train.loop import Trainer
from nanolm.train.optimizer import build_optimizer
from nanolm.train.scheduler import build_scheduler

BLOCK_SIZE = 8
TRAIN_BLOCKS = 32
VAL_BLOCKS = 4
VOCAB = 64
TOTAL_STEPS = 50
SEED = 123


def make_dataset(root: Path) -> Path:
    """在临时目录造一套与 M1 产物同构的小数据."""
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)

    tokens = rng.integers(0, VOCAB, size=(TRAIN_BLOCKS, BLOCK_SIZE), dtype=np.uint16)
    tokens.tofile(root / "train.bin")
    val_tokens = rng.integers(0, VOCAB, size=(VAL_BLOCKS, BLOCK_SIZE), dtype=np.uint16)
    val_tokens.tofile(root / "val.bin")
    np.save(root / "block_order.npy", rng.permutation(TRAIN_BLOCKS).astype(np.int32))

    stats = {
        "block_size": BLOCK_SIZE,
        "train_blocks": TRAIN_BLOCKS,
        "val_blocks": VAL_BLOCKS,
        "seed": SEED,
        "parquet_sha256": "0" * 64,
        "tokenizer_sha256": "0" * 64,
    }
    (root / "stats.json").write_text(json.dumps(stats), encoding="utf-8")
    return root


def make_configs() -> tuple[ModelConfig, TrainConfig]:
    model_config = ModelConfig(
        vocab_size=VOCAB,
        d_model=32,
        n_layers=2,
        n_heads=4,
        ffn_hidden=64,
        context_length=BLOCK_SIZE,
    )
    train_config = TrainConfig(
        batch_size=2,
        context_length=BLOCK_SIZE,
        grad_accum=1,
        lr_peak=1e-2,
        warmup_steps=2,
        decay_ratio=0.2,
        weight_decay=0.0,
        dtype="float32",
        seed=SEED,
    )
    return model_config, train_config


def build_trainer(data_root: Path) -> tuple[GPT, torch.optim.Optimizer, object, Trainer]:
    """按固定种子构造模型、优化器、调度器与训练循环."""
    model_config, train_config = make_configs()
    configure_determinism(train_config.seed)

    model = GPT(model_config)
    optimizer = build_optimizer(model, train_config)
    scheduler = build_scheduler(
        optimizer,
        total_steps=TOTAL_STEPS,
        warmup_steps=train_config.warmup_steps,
        decay_ratio=train_config.decay_ratio,
        final_ratio=train_config.lr_final_ratio,
    )
    data = TokenBlocks(data_root, split="train", seed=train_config.seed)
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        data=data,
        config=train_config,
        device=torch.device("cpu"),
    )
    return model, optimizer, scheduler, trainer


def run_steps(trainer: Trainer, steps: int) -> None:
    for _ in range(steps):
        trainer.step()


def assert_bitwise_identical(left: GPT, right: GPT) -> None:
    for (name, tensor), (other_name, other_tensor) in zip(
        left.state_dict().items(), right.state_dict().items(), strict=True
    ):
        assert name == other_name
        assert torch.equal(tensor, other_tensor), f"参数 {name} 不一致"


def test_checkpoint_restores_bitwise(tmp_path: Path) -> None:
    data_root = make_dataset(tmp_path / "tokens")
    model_config, train_config = make_configs()

    # 参考轨迹: 不间断 50 步
    reference_model, _, _, reference_trainer = build_trainer(data_root)
    run_steps(reference_trainer, TOTAL_STEPS)

    # 中断轨迹: 25 步 -> 保存 -> 重新构造 -> 恢复 -> 25 步
    model, optimizer, scheduler, trainer = build_trainer(data_root)
    run_steps(trainer, TOTAL_STEPS // 2)
    path = tmp_path / "ckpt.pt"
    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        global_step=trainer.state.global_step,
        blocks_seen=trainer.state.blocks_seen,
        model_config=model_config,
        train_config=train_config,
        data_meta=data_manifest(data_root),
    )

    resumed_model, resumed_optimizer, resumed_scheduler, resumed_trainer = build_trainer(data_root)
    restored = load_checkpoint(
        path,
        model=resumed_model,
        optimizer=resumed_optimizer,
        scheduler=resumed_scheduler,
        model_config=model_config,
        train_config=train_config,
    )
    resumed_trainer.state.global_step = restored["global_step"]
    resumed_trainer.state.blocks_seen = restored["blocks_seen"]
    run_steps(resumed_trainer, TOTAL_STEPS // 2)

    assert resumed_trainer.state.global_step == TOTAL_STEPS
    assert resumed_trainer.state.blocks_seen == reference_trainer.state.blocks_seen
    assert_bitwise_identical(reference_model, resumed_model)

    # 优化器状态也必须逐位一致: 一阶矩、二阶矩与步数
    reference_state = reference_trainer.optimizer.state_dict()["state"]
    resumed_state = resumed_trainer.optimizer.state_dict()["state"]
    assert reference_state.keys() == resumed_state.keys()
    for key in reference_state:
        for field in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(reference_state[key][field], resumed_state[key][field])
        assert reference_state[key]["step"] == resumed_state[key]["step"]


def test_save_is_atomic(tmp_path: Path) -> None:
    """保存后不应残留 .tmp 文件."""
    data_root = make_dataset(tmp_path / "tokens")
    model_config, train_config = make_configs()
    model, optimizer, scheduler, trainer = build_trainer(data_root)
    run_steps(trainer, 2)

    path = tmp_path / "ckpt.pt"
    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        global_step=trainer.state.global_step,
        blocks_seen=trainer.state.blocks_seen,
        model_config=model_config,
        train_config=train_config,
        data_meta=data_manifest(data_root),
    )

    assert path.exists()
    assert not list(tmp_path.glob("*.tmp"))


def test_config_mismatch_rejected(tmp_path: Path) -> None:
    """用不同结构恢复必须报错, 即使参数形状恰好兼容."""
    data_root = make_dataset(tmp_path / "tokens")
    model_config, train_config = make_configs()
    model, optimizer, scheduler, trainer = build_trainer(data_root)

    path = tmp_path / "ckpt.pt"
    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        global_step=1,
        blocks_seen=2,
        model_config=model_config,
        train_config=train_config,
        data_meta=data_manifest(data_root),
    )

    other_config = ModelConfig(
        vocab_size=VOCAB,
        d_model=32,
        n_layers=3,
        n_heads=4,
        ffn_hidden=64,
        context_length=BLOCK_SIZE,
    )
    other_model = GPT(other_config)
    other_optimizer = build_optimizer(other_model, train_config)
    other_scheduler = build_scheduler(other_optimizer, TOTAL_STEPS, 2, 0.2, 0.1)

    with pytest.raises(ValueError, match="模型配置"):
        load_checkpoint(
            path,
            model=other_model,
            optimizer=other_optimizer,
            scheduler=other_scheduler,
            model_config=other_config,
            train_config=train_config,
        )


def test_blocks_seen_advances_by_batch() -> None:
    """每个微批消费 batch_size 个块, 一次优化步消费 batch_size * grad_accum 个."""
    data_root = Path("/tmp") / "opencode_blocks_seen_test"
    make_dataset(data_root)

    _, _, _, trainer = build_trainer(data_root)
    trainer.step()

    config = trainer.config
    assert trainer.state.blocks_seen == config.batch_size * config.grad_accum
