"""参数计数: 用两条独立路径核对模型参数量.

理论依据见计划书 3.2 节. 对 $V$ 词表、$d$ 隐藏维、$L$ 层、$H$ 查询头、
$H_{kv}$ 个 KV 头、$d_h = d/H$、前馈中间维 $d_{ff}$ 的结构, 有

    N = V*d + L*(2*d^2 + 2*d*H_kv*d_h + 3*d*d_ff + 2*d + 2*d_h) + d

各项来源:
    2*d^2          Q 投影 (d x d) 与输出投影 (d x d)
    2*d*H_kv*d_h   K 与 V 投影
    3*d*d_ff       SwiGLU 的 gate, up, down 三个矩阵
    2*d            两个子层前置 RMSNorm 的 gamma
    2*d_h          QK-Norm 的两组 gamma
    d              末端 RMSNorm 的 gamma

两条路径:
    1. closed_form: 直接实现上式, 不含任何模型对象;
    2. parameter_inventory: 逐模块列出参数张量的形状后求和, 相当于把模型的
       参数表"摊平"写出来, 不依赖任何前向逻辑.

两条路径必须给出同一个数. 若不等, 说明公式或清单之一写错, 脚本以非零状态
退出; 这是配置改动后的第一道校验, 见计划书 11.2 节.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import yaml

# 配置中必须出现的字段. n_kv_heads 可缺省, 缺省时等于 n_heads (即 MHA).
REQUIRED_KEYS = ("vocab_size", "d_model", "n_layers", "n_heads", "ffn_hidden")

# 公开基线 [1] 的配置, 用于交叉验证公式本身是否写对.
# 它采用 GQA: 6 个查询头, 2 个 KV 头, 因此同时覆盖了 H_kv < H 的情形.
VERTEX_CONFIG: dict[str, Any] = {
    "vocab_size": 32000,
    "d_model": 384,
    "n_layers": 10,
    "n_heads": 6,
    "n_kv_heads": 2,
    "ffn_hidden": 1536,
}
VERTEX_TOTAL = 33_924_224  # 该模型 safetensors 的实际参数量


def numel(shape: tuple[int, ...]) -> int:
    r"""返回张量的元素个数, 即参数个数.

    对形状 $(s_1, ..., s_k)$, 元素个数为 $\prod_i s_i$.
    """
    total = 1
    for size in shape:
        total *= size
    return total


def load_config(path: Path) -> dict[str, Any]:
    """读取并校验 YAML 配置, 返回补齐缺省字段后的字典."""
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    missing = [key for key in REQUIRED_KEYS if key not in config]
    if missing:
        raise SystemExit(f"配置 {path} 缺少字段: {missing}")
    config.setdefault("n_kv_heads", config["n_heads"])

    d_model = config["d_model"]
    for key in ("n_heads", "n_kv_heads"):
        if d_model % config[key] != 0:
            raise SystemExit(f"d_model={d_model} 不能被 {key}={config[key]} 整除")
    return config


def closed_form(config: dict[str, Any]) -> dict[str, int]:
    """路径 1: 直接按 3.2 节的闭式公式计算, 并按分量拆分.

    返回值中的键同时用于打印分量占比; total 是两条路径要比对的数.
    """
    vocab = config["vocab_size"]
    d_model = config["d_model"]
    n_layers = config["n_layers"]
    n_heads = config["n_heads"]
    n_kv_heads = config["n_kv_heads"]
    head_dim = d_model // n_heads
    ffn_hidden = config["ffn_hidden"]

    # 单层内的三组参数
    attention = 2 * d_model * d_model + 2 * d_model * n_kv_heads * head_dim
    swiglu = 3 * d_model * ffn_hidden
    norm = 2 * d_model

    # QK-Norm 的 gamma 逐头共享形状, 合计 2 * head_dim
    qk_norm = 2 * head_dim

    per_layer = attention + swiglu + norm + qk_norm
    embedding = vocab * d_model
    final_norm = d_model

    return {
        "embedding": embedding,
        "attention": n_layers * (attention + qk_norm),
        "swiglu": n_layers * swiglu,
        "norm": n_layers * norm + final_norm,
        "per_layer": per_layer,
        "total": embedding + n_layers * per_layer + final_norm,
    }


def parameter_inventory(config: dict[str, Any]) -> list[tuple[str, tuple[int, ...], str]]:
    """路径 2: 逐模块列出 (名称, 形状, 分量) 三元组.

    每个形状对应计划书 3.8 节的一个实际张量, 名称沿用 PyTorch 的模块命名,
    以便与 M2 阶段真实模型的 `named_parameters()` 逐项对照.
    """
    vocab = config["vocab_size"]
    d_model = config["d_model"]
    n_layers = config["n_layers"]
    n_heads = config["n_heads"]
    n_kv_heads = config["n_kv_heads"]
    head_dim = d_model // n_heads
    ffn_hidden = config["ffn_hidden"]

    rows: list[tuple[str, tuple[int, ...], str]] = [("token_embedding.weight", (vocab, d_model), "embedding")]

    for layer in range(n_layers):
        prefix = f"layers.{layer}."
        rows.extend(
            [
                # 注意力: Q 为 (d, d), K/V 为 (H_kv*d_h, d), 输出投影为 (d, d)
                (prefix + "attn.q_proj.weight", (d_model, d_model), "attention"),
                (prefix + "attn.k_proj.weight", (n_kv_heads * head_dim, d_model), "attention"),
                (prefix + "attn.v_proj.weight", (n_kv_heads * head_dim, d_model), "attention"),
                (prefix + "attn.o_proj.weight", (d_model, d_model), "attention"),
                # QK-Norm: 逐头维度的 gamma, 形状为 (d_h,)
                (prefix + "attn.q_norm.weight", (head_dim,), "attention"),
                (prefix + "attn.k_norm.weight", (head_dim,), "attention"),
                # SwiGLU: 两个升维矩阵与一个降维矩阵
                (prefix + "ffn.gate_proj.weight", (ffn_hidden, d_model), "swiglu"),
                (prefix + "ffn.up_proj.weight", (ffn_hidden, d_model), "swiglu"),
                (prefix + "ffn.down_proj.weight", (d_model, ffn_hidden), "swiglu"),
                # 两个子层前置 RMSNorm 的 gamma
                (prefix + "norm1.weight", (d_model,), "norm"),
                (prefix + "norm2.weight", (d_model,), "norm"),
            ]
        )

    rows.append(("final_norm.weight", (d_model,), "norm"))
    return rows


def print_detail(rows: list[tuple[str, tuple[int, ...], str]]) -> None:
    """按模块打印参数清单, 用于与真实模型的 named_parameters() 对照."""
    print("参数清单:")
    for name, shape, _ in rows:
        shape_text = " x ".join(str(size) for size in shape)
        print(f"  {name:<40} {shape_text:>22} {numel(shape):>14,}")


def print_summary(config: dict[str, Any], closed: dict[str, int], rows: list[tuple[str, tuple[int, ...], str]]) -> int:
    """打印分量占比与两条路径的对比, 返回清单路径的总数."""
    inventory_total = sum(numel(shape) for _, shape, _ in rows)

    print("分量占比:")
    for key in ("embedding", "attention", "swiglu", "norm"):
        value = closed[key]
        share = 100.0 * value / closed["total"]
        print(f"  {key:<10} {value:>14,}  {share:>6.2f}%")
    print(f"  {'总计':<8} {closed['total']:>14,}")

    d_model = config["d_model"]
    head_dim = d_model // config["n_heads"]
    print(
        f"\n结构: d_model={d_model}, n_layers={config['n_layers']}, "
        f"n_heads={config['n_heads']}, n_kv_heads={config['n_kv_heads']}, "
        f"head_dim={head_dim}, ffn_hidden={config['ffn_hidden']}"
    )
    print(f"单层参数: {closed['per_layer']:,}")
    print(f"\n闭式公式: {closed['total']:,}")
    print(f"参数清单: {inventory_total:,}")
    return inventory_total


def main() -> int:
    parser = argparse.ArgumentParser(description="用闭式公式与参数清单两条路径核对参数量")
    parser.add_argument("--config", type=Path, default=Path("configs/model_55m.yaml"))
    parser.add_argument("--detail", action="store_true", help="逐模块打印参数清单")
    parser.add_argument("--verify-vertex", action="store_true", help="同时用公开基线配置交叉验证公式")
    args = parser.parse_args()

    config = load_config(args.config)
    closed = closed_form(config)
    rows = parameter_inventory(config)

    if args.detail:
        print_detail(rows)
        print()

    inventory_total = print_summary(config, closed, rows)

    failed = False
    if inventory_total != closed["total"]:
        print(f"\n[FAIL] 两条路径不一致: 公式 {closed['total']:,} != 清单 {inventory_total:,}")
        failed = True

    if args.verify_vertex:
        vertex = closed_form(VERTEX_CONFIG)
        status = "OK" if vertex["total"] == VERTEX_TOTAL else "FAIL"
        print(f"\n[交叉验证] 公开基线: 公式 {vertex['total']:,} vs 实际 {VERTEX_TOTAL:,} -> {status}")
        failed = failed or vertex["total"] != VERTEX_TOTAL

    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
