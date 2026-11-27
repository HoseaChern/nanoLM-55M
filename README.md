# 55 M 参数 GPT: 从零实现、预训练与微调

在单张 RTX 4060 Laptop(8 GB)上, 以 PyTorch 从零实现一个 55,326,720 参数的
Decoder-only 语言模型, 完成 1.50 B token 预训练、生成样例与两个中文分类任务
的微调对照. M0–M6 于 2026-11-22 完成并冻结在 tag `m6-complete`;
M7–M9(推理、消融与可视化)于 2026-11-27 追加.

代码: <https://github.com/HoseaChern/nanoLM-55M> ·
权重: <https://huggingface.co/HoseaChern/nanoLM-55M> ·
报告: [docs/report/report.pdf](docs/report/report.pdf)

## 关键结果

| 项目 | 结果 |
| --- | --- |
| 参数 | 55,326,720(d=512, 12 层, 8 头, 上下文 1024, 词表 32768) |
| 预训练 | 1.50 B token, 15,274 步, 15.04 h, 27.7 K tok/s |
| 验证损失 | 2.9349 nats/token = 4.2342 bit/token(语料 $H_1$ = 11.8063) |
| 编译加速 | 吞吐 1.82 倍, 峰值显存 6.16 → 3.93 GB |
| 推理缓存 | KV cache 3.37 倍(600 token 上下文) |
| THUCNews 14 类 | 全参微调 macro-F1 0.9381 ± 0.0009 |
| ChnSentiCorp 2 类 | 全参微调 macro-F1 0.9150 ± 0.0071 |

## 五分钟自检

在仓库根目录执行一次 `uv sync`, 然后运行:

```bash
uv run python -m scripts.env_check
uv run python -m tools.count_params --verify-vertex
PYTHONPATH= uv run pytest tests -q
```

预期: 环境五项检查为 OK; 参数量 55,326,720 与公开基线 33,924,224 均复算一致;
75 项测试通过. 完整流程见 `docs/reproduction.md`.

## 环境

| 项目 | 值 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 4060 Laptop, 可见 7.66 GiB |
| 软件 | Python 3.12, torch 2.11.0+cu128, CUDA 12.8 |
| 工程 | 独立 uv 工程; 运行时依赖见 `pyproject.toml` |

## 仓库结构

```plaintext
nanoLM-55M/
├── pyproject.toml  依赖与工具配置
├── LICENSE         Apache-2.0
├── configs/        模型、预训练与微调配置
├── nanolm/         data / models / train / eval
├── scripts/        命令行入口
├── tools/          计数、标定、汇总
├── tests/          75 项单元测试
├── experiments/    run(可变输出) / logs(只读归档)
├── data/           原始数据与 token 块(不入库)
└── out/            检查点与日志(不入库)
```

## 文档

| 文档 | 内容 |
| --- | --- |
| [docs/index.md](docs/index.md) | 阅读入口与文档依赖关系 |
| [docs/design.md](docs/design.md) | 假设、公式、架构与训练设计 |
| [docs/reproduction.md](docs/reproduction.md) | 分阶段命令与验收 |
| [docs/experiments.md](docs/experiments.md) | M0–M9 实测记录与判据 |
| [docs/report/report.pdf](docs/report/report.pdf) | 总报告(PDF) |
| [docs/troubleshooting.md](docs/troubleshooting.md) | 环境与运行故障 |
| [docs/references.md](docs/references.md) | 参考文献 |
| [README_EN.md](README_EN.md) | 本文件的英文版 |

## 数据与许可

| 数据 | 用途 | 来源 |
| --- | --- | --- |
| tinybrain dataset nano(0.99 B token) | 预训练 | ModelScope `caiwangzsnm/tinybrain-dataset` |
| THUCNews | 14 类新闻主题微调 | Hugging Face `SirlyDreamer/THUCNews` |
| ChnSentiCorp | 二分类情感微调 | Hugging Face `lansinuote/ChnSentiCorp` |

数据与检查点不进入版本控制. 预训练最终检查点为 `out/ckpt_0015274.pt`
(885 MB), 复现时可重新生成.

## 许可

代码以 Apache-2.0 许可发布, 见 `LICENSE`. 数据与检查点不在本仓库内, 其许可
与引用方式见上述数据来源.
