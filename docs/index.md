# 文档入口

本仓库是一个学习性复现项目: 在单张 8 GB 显卡与约 15 小时内走通中文 GPT 的
完整流程, 目的不是提出新结构, 而是让每个数值都能由公式、代码与日志复算.
本目录记录其设计、复现步骤与实验记录. 所有命令以仓库根目录为工作目录, 并以
`uv run` 使用仓库环境.

## 阅读路径

| 目的 | 文档 |
| --- | --- |
| 了解系统与每项选择的依据 | [design.md](design.md) |
| 从零复现数据、训练与微调 | [reproduction.md](reproduction.md) |
| 核对实测数值、判据与偏差 | [experiments.md](experiments.md) |
| 排查环境或运行故障 | [troubleshooting.md](troubleshooting.md) |
| 查文献 | [references.md](references.md) |
| 阅读总报告 | [report/report.pdf](report/report.pdf) |
| 下载最终权重 | [Hugging Face](https://huggingface.co/HoseaChern/nanoLM-55M) |

依赖关系为 `design → reproduction → experiments`; `troubleshooting` 与
`references` 可随时查阅.

## 文档约定

1. 可执行命令只出现在 `reproduction.md`, 其他文档通过锚点引用.
2. 数值的唯一来源是 `../experiments/logs/mN/` 下的归档文件, `experiments.md`
   负责汇总并链接到对应文件; 阶段目录只放归档, 临时输出写 `../experiments/run/`.
3. 机器相关参数集中在 `reproduction.md` 的环境一节, 换机时只改该处.
4. 项目顶层说明见 `../README.md`, 英文版为 `../README_EN.md`.
5. `../experiments/logs/decisions.md` 写于项目进行期间, 其中"计划书 X 节"指
   拆分前的 `Plan.md`; 对应主题在 [design.md](design.md) 与
   [reproduction.md](reproduction.md) 中查找.

## 代码索引

每个源文件在此登记. "调用者"给出直接或间接的调用关系; 没有被登记的代码
视为不属于本仓库.

### 脚本入口

| 文件 | 职责 | 调用者 |
| --- | --- | --- |
| `scripts/env_check.py` | 环境自检 | 用户直接(README 自检) |
| `scripts/prepare.py` | 预训练数据管线 | 用户直接(reproduction §2) |
| `scripts/prepare_cls.py` | 分类数据构建 | 用户直接(§7) |
| `scripts/train.py` | 预训练与续训 | 用户直接(§4、§5) |
| `scripts/lr_sweep.py` | 学习率校准 | 用户直接(§5) |
| `scripts/evaluate.py` | 验证损失 | 用户直接(§5) |
| `scripts/sample.py` | 生成样例 | 用户直接(§5);`--no-cache` 可关缓存 |
| `scripts/benchmark_generate.py` | KV cache 推理基准与长度扫描 | 用户直接(§8) |
| `scripts/profile_step.py` | 逐组件计时 | 用户直接(§6) |
| `scripts/finetune_cls.py` | 分类微调 | 用户直接(§7) |
| `scripts/finetune_lora.py` | LoRA 微调 | 用户直接(§7) |
| `scripts/visualize.py` | 生成报告用图 | 用户直接(§10) |
| `scripts/ablate.py` | 架构消融(支持 `--seed` 噪声对照) | 用户直接(§9) |
| `scripts/export_hf.py` | 导出权重、配置与模型卡 | 用户直接(§11) |

### 工具

| 文件 | 职责 | 调用者 |
| --- | --- | --- |
| `tools/count_params.py` | 参数量双路核对 | 用户直接(§1) |
| `tools/bench_peak.py` | bf16 峰值算力 | 用户直接(§1) |
| `tools/summarize_run.py` | 训练日志汇总 | 用户直接(§4、§6);`train.py --collect` 间接 |
| `tools/nightly_report.py` | 每夜记录行 | 用户直接(§5);`train.py --collect` 间接 |
| `tools/aggregate_cls.py` | 分类结果汇总 | 用户直接(§7) |

### 包模块

| 文件 | 职责 | 调用者 |
| --- | --- | --- |
| `nanolm/data/prepare.py` | parquet 到 token 流 | `scripts/prepare.py`;`tests/test_data.py` |
| `nanolm/data/blocks.py` | memmap、置换与 blocks_seen | `scripts/train.py`;训练循环 |
| `nanolm/data/cls.py` | 分类数据采样与切分 | `scripts/prepare_cls.py`;微调脚本;`tests/test_cls.py` |
| `nanolm/models/norm.py` | RMSNorm | attention、block、gpt;`tests/test_norm.py` |
| `nanolm/models/rope.py` | RoPE 与位置偏移 | attention;`tests/test_rope.py` |
| `nanolm/models/attention.py` | QK-Norm、RoPE、SDPA、KV cache | block;`tests/test_attention.py`、`test_cache.py` |
| `nanolm/models/ffn.py` | SwiGLU | block;`tests/test_block.py` |
| `nanolm/models/block.py` | Pre-LN 块 | gpt;`tests/test_block.py` |
| `nanolm/models/gpt.py` | 完整模型、普通与缓存前向 | 训练、评估、采样;`tests/test_model.py` |
| `nanolm/models/classifier.py` | 分类头与池化 | 微调脚本;`tests/test_cls.py` |
| `nanolm/models/lora.py` | 低秩适配器 | `scripts/finetune_lora.py`;`tests/test_cls.py` |
| `nanolm/train/config.py` | 训练配方与校验 | `scripts/train.py`;`tests` 间接 |
| `nanolm/train/optimizer.py` | AdamW 参数分组 | `scripts/train.py` |
| `nanolm/train/scheduler.py` | WSD 调度 | `scripts/train.py`;`scripts/lr_sweep.py`;`tests/test_scheduler.py` |
| `nanolm/train/checkpoint.py` | 七项状态与原子写 | `scripts/train.py`;`tests/test_checkpoint.py` |
| `nanolm/train/loop.py` | 训练步与日志 | `scripts/train.py` |
| `nanolm/train/finetune.py` | 微调配置与循环 | `scripts/finetune_cls.py`、`finetune_lora.py` |
| `nanolm/eval/evaluate.py` | 验证损失 | `scripts/evaluate.py` |
| `nanolm/eval/loader.py` | 检查点加载与配置核对 | evaluate、sample、benchmark |
| `nanolm/eval/sample.py` | 采样(含缓存路径) | `scripts/sample.py`、`benchmark_generate.py` |
| `nanolm/eval/metrics.py` | 准确率、macro-F1、混淆矩阵 | 微调循环;`tools/aggregate_cls.py` |
| `nanolm/eval/attention_viz.py` | 注意力、RoPE、损失、混淆矩阵、逐类 F1、吞吐与消融绘图 | `scripts/visualize.py`;`tests/test_viz.py` |
| `nanolm/models/ablation.py` | 消融变体构造 | `scripts/ablate.py`;`tests/test_ablation.py` |
| `conftest.py` | pytest 导入根 | pytest 间接 |

### 工程配置

| 文件 | 职责 |
| --- | --- |
| `pyproject.toml` | 依赖、索引、ruff 与 pytest 配置 |
| `uv.lock` | 依赖锁定 |
| `.markdownlint.json` | Markdown 规则 |
| `.github/workflows/lint.yml` | CI: ruff 与 markdownlint |
| `configs/*.yaml` | 模型、预训练、微调配置 |
| `tests/*.py` | 75 项单元测试(含缓存、绘图与消融) |
| `docs/figures/*.png` | 报告用图, 由 `scripts/visualize.py` 生成 |
| `docs/report/report.tex` | 总报告源文件(xelatex) |
| `docs/report/report.pdf` | 总报告编译产物 |
| `docs/hf_model_card.md` | Hugging Face 模型卡源文件 |
| `CITATION.cff` | 仓库引用元数据(GitHub 引用按钮) |
