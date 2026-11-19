"""完整模型的单元测试, 对应计划书 3.10 节表格第七行.

检查项:
    1. 输出形状 (B, T, V) 与 loss 的数值;
    2. 嵌入绑定: lm_head 与 token_embedding 是同一张量;
    3. 参数量等于 3.2 节的闭式值;
    4. 初始化后残差流的均方值不随深度爆炸 (3.9 节).
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from src.models.gpt import GPT, ModelConfig

CONFIG_PATH = Path("configs/model_55m.yaml")
EXPECTED_PARAMS = 55_326_720


def tiny_config(**overrides: object) -> ModelConfig:
    """小配置, 用于快速验证前向逻辑."""
    defaults: dict[str, object] = {
        "vocab_size": 128,
        "d_model": 32,
        "n_layers": 2,
        "n_heads": 4,
        "ffn_hidden": 64,
        "context_length": 16,
    }
    defaults.update(overrides)
    return ModelConfig(**defaults)  # type: ignore[arg-type]


def test_forward_shapes_without_targets() -> None:
    model = GPT(tiny_config())
    input_ids = torch.randint(0, 128, (2, 16))

    logits, loss = model(input_ids)

    assert logits.shape == (2, 16, 128)
    assert loss is None


def test_loss_matches_manual_cross_entropy() -> None:
    torch.manual_seed(0)
    model = GPT(tiny_config())
    input_ids = torch.randint(0, 128, (2, 16))
    targets = torch.randint(0, 128, (2, 16))

    logits, loss = model(input_ids, targets)
    manual = F.cross_entropy(logits.reshape(-1, 128), targets.reshape(-1))

    assert torch.allclose(loss, manual)


def test_embeddings_are_tied() -> None:
    model = GPT(tiny_config(tie_embeddings=True))
    assert model.lm_head.weight is model.token_embedding.weight


def test_embeddings_can_be_untied() -> None:
    """关闭绑定后两块权重相互独立, 参数量也会多出 V*d."""
    model = GPT(tiny_config(tie_embeddings=False))
    assert model.lm_head.weight is not model.token_embedding.weight
    assert model.lm_head.weight.shape == model.token_embedding.weight.shape


def test_parameter_count_matches_closed_form() -> None:
    """完整配置 (55 M) 的参数量必须与 3.2 节的公式逐位一致."""
    config = ModelConfig.from_yaml(CONFIG_PATH)
    model = GPT(config)

    total = sum(parameter.numel() for parameter in model.parameters())
    assert total == EXPECTED_PARAMS


def test_from_yaml_rejects_unknown_fields(tmp_path: Path) -> None:
    """配置里多出的键必须报错, 避免改名后的字段被静默忽略."""
    path = tmp_path / "bad.yaml"
    path.write_text(
        "vocab_size: 128\nd_model: 32\nn_layers: 2\nn_heads: 4\nffn_hidden: 64\nunknown_key: 1\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        ModelConfig.from_yaml(path)


def test_initial_activation_does_not_explode_with_depth() -> None:
    """初始化后, 各块输入激活的均方根不应随深度单调增长.

    残差分支的输出投影乘了 $1/\\sqrt{2L}$, 因此第 L 层与第 1 层的激活均方根
    应保持在同一量级. 这里用 [0.5, 2.0] 作为宽松区间: 该系数是经验选择,
    测试只排除"随深度爆炸"这一失效模式.
    """
    torch.manual_seed(0)
    config = tiny_config(n_layers=8, d_model=64, n_heads=4, ffn_hidden=128)
    model = GPT(config)

    rms_values: list[float] = []
    hooks = [
        block.register_forward_hook(
            lambda module, inputs, output, box=rms_values: box.append(inputs[0].pow(2).mean().sqrt().item())
        )
        for block in model.blocks
    ]
    with torch.no_grad():
        model(torch.randint(0, 128, (2, 16)))
    for hook in hooks:
        hook.remove()

    ratio = rms_values[-1] / rms_values[0]
    assert 0.5 < ratio < 2.0, f"末层/首层激活均方根比值为 {ratio:.3f}"
