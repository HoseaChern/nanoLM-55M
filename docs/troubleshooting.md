# 故障排查

本文记录本项目实际遇到并解决的问题, 以及对应的诊断命令. 命令的工作目录与
前缀约定见 [reproduction.md](reproduction.md).

## 1. 环境

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| `ModuleNotFoundError: No module named 'src'` | 不在 `Transformer/` 下执行, 或用 `python scripts/x.py` 而非 `-m` | 切到本目录, 用 `python -m` |
| `uv run` 用了错误的解释器 | 漏掉 `--project ../..` | 补上该参数, 使用工作区根环境 |
| `torch.cuda.is_available()` 为 False | uv 解析到 CPU wheel | 检查 `torch.version.cuda`; 根目录 `uv sync --reinstall`, 核对 `pyproject.toml` 的 `pytorch-cu128` 源 |
| `uv add` 报 429 | 镜像限流 | 等待后重试, 不改用手工 pip |
| pytest 报 `No module named 'lark'` | shell 已 source ROS 2, 其 pytest 插件被加载 | 命令前加 `PYTHONPATH=` |
| GitHub / Hugging Face 连接超时 | 网络策略 | 分词器走 jsDelivr; 数据集走 hf-mirror 或 ModelScope |

## 2. 数据

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| THUCNews 下载在中途停止 | 服务器主动断开连接 | 用 `-C -` 断点续传并循环重试; 多分片并行 |
| 解码结果出现 `▁` | 分词器未配置 decoder | 阅读时替换为空格, 不影响训练 |
| 解码结果出现 `<0x0A>` | 字节回退 token | `src/eval/sample.py` 已还原为字节再按 UTF-8 解码 |
| 验证集占比偏离 1% | `--val-percent` 改动 | 恢复默认 1 |
| 记账恒等式失败 | 写入中断或参数改动 | 删除 `data/tokens` 后重跑, 不手工修补 |

## 3. 训练

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| 第 2 步 OOM(预训练) | 交叉熵要把 $(B,1023,32768)$ 的 logits 上转 fp32 | 微批 6 × 累积 16; 设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` |
| OOM(分类微调) | 512 token × 32 的激活超限 | 微批 16 |
| 编译后第一步很慢 | 首次编译 | 正常; 汇总时丢弃前 20 步 |
| 编译提示 `Not enough SMs` | 显卡规模不足, 跳过自动调优 | 正常; 实测仍有 1.82 倍提升 |
| `--resume latest` 报没有检查点 | `out/` 为空或换了目录 | 指定检查点路径, 或从头训练 |
| 恢复被拒绝(配置不一致) | 中途改了训练配置 | 恢复原配置, 或另起 `--out` 目录 |
| `--max-steps` 小于当前步数 | 目标已达成或写错 | 改大边界 |
| 恢复后 loss 跳变 | 数据或配置不一致 | 检查点已校验; 核对 `blocks_seen` 与数据文件 |
| `Ctrl-C` 后丢进度 | 当前步未写完 | 回到最近检查点, 最多回退 250 步 |

## 4. 评估与采样

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| 采样很慢 | 每生成一个 token 重新前向整段上下文 | 缩短 `--max-new-tokens`, 或改用更长的批处理 |
| 序列超过 1024 报错 | 位置表长度固定 | 截断输入 |
| SDPA 与手写实现数值差 | 融合内核与逐步实现的浮点差异 | 测试容差为 $10^{-5}$; 训练只走 SDPA |

## 5. 诊断命令

```bash
uv run --project ../.. python -m scripts.env_check
nvidia-smi --query-gpu=name,memory.used,memory.total,clocks.sm --format=csv
tail -n 3 out/log.jsonl
ls -lh out/ckpt_*.pt
PYTHONPATH= uv run --project ../.. pytest tests -q
```
