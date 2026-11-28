# 实验记录

这是一份学习性复现项目的实验记录. M0–M6 于 2026-11-19 至 2026-11-22 完成,
冻结在 tag `m6-complete`
(`b0a0612`); M7–M9 于 2026-11-27 追加. 本文按里程碑记录实测值、判据与
偏差; 命令见 [reproduction.md](reproduction.md), 设计见
[design.md](design.md). 全部原始记录按阶段存放于 `experiments/logs/mN/`.

## 1. 时间线与提交

| 里程碑 | 完成日期 | 主要提交 |
| --- | --- | --- |
| M0 环境与预算标定 | 2026-11-19 | `c6bbed4` |
| M1 数据管线 | 2026-11-19 | `d73d73c` |
| M2 模型模块与测试 | 2026-11-19 | `6c2d8a9` |
| M3 训练循环与逐位续训 | 2026-11-19 | `6ecbe30` |
| M4 学习率校准 | 2026-11-19 | `5d4155c` |
| M4 预训练收尾 | 2026-11-22 | `4b8b3dc` |
| M5 提速对照 | 2026-11-22 | `2baf5a5` |
| M6 分类微调 | 2026-11-22 | `d57b734`、`b0a0612` |
| M7 推理与 KV cache | 2026-11-27 | `c307b32` |
| M8 架构消融 | 2026-11-27 | `e26549b` |
| M9 可视化 | 2026-11-27 | `7ce4fad` |

## 2. M0 环境与预算标定

| 项目 | 实测 |
| --- | --- |
| GPU | RTX 4060 Laptop, 可见 7.66 GiB |
| torch / CUDA | 2.11.0+cu128 / 12.8 |
| 计算能力 | 8.9 |
| bf16 | 可用 |
| 参数量(双路) | 55,326,720 |
| 公开基线复算 | 33,924,224(与实际一致) |
| bf16 峰值 | 28.1 TFLOPS |
| 计划有效算力对应 MFU | 0.452 |

判据: 峰值下 MFU 落在 [0.15, 0.50]; 通过. 预热 5 次时只得到 22.8 TFLOPS,
预热 200 次后为 28.1, 差异记录在 `../experiments/logs/decisions.md`.

归档: [m0-2026-11-19.json](../experiments/logs/m0/environment.json).

## 3. M1 数据管线

| 项目 | 实测 |
| --- | --- |
| 文档 | train 535,177 / val 5,439 |
| token | train 986,746,776 / val 9,955,930 |
| 块数 | train 963,619 / val 9,722 |
| 残段 | train 920 / val 602 |
| 验证占比 | 0.9989% |
| 语料 $H_1$ | 11.8063 bit/token |
| 耗时 | 110 s |

四条记账恒等式通过; 验证集占比落在 $1\%\pm0.1\%$; 8 项数据测试通过. 归档:
[m1-2026-11-19.json](../experiments/logs/m1/data.json).

## 4. M2 模型模块

| 项目 | 实测 |
| --- | --- |
| 参数量 | 55,326,720(与闭式公式一致) |
| 测试 | 37 项通过(当时) |
| 初始化后激活均方根 | 首层 0.0192, 末层 0.0212, 比值 1.10 |

验收: RoPE 相对性散布 $<10^{-5}$; 因果性通过; 残差路径无归一化. 归档:
[m2-2026-11-19.json](../experiments/logs/m2/params.json).

## 5. M3 训练循环与续训

200 步预算复核(丢弃前 20 步):

| 项目 | 实测 | 计划 |
| --- | --- | --- |
| step time | 3.574 s | 3.15 s |
| 吞吐 | 27,479 tok/s | 31,169 |
| 峰值显存 | 6.16 GB | < 6.5 GB |
| 有效算力 | 1.119e13 FLOP/s | 1.27e13 |
| MFU | 0.399 | 0.45 |

逐位续训通过: 50 步不间断与"25 步 + 保存 + 重建 + 恢复 + 25 步"的参数与
Adam 状态全部 `torch.equal`. 归档:
[m3-2026-11-19.json](../experiments/logs/m3/budget-check.json).

## 6. M4 预训练

### 6.1 学习率校准

| 峰值学习率 | 末 50 步损失 | 梯度峰值 |
| --- | --- | --- |
| 1e-3 | 5.4922 | 8.51 |
| 2e-3 | 5.4998 | 24.92 |
| 3e-3 | 5.6965 | 12.39 |

取 1e-3: 与 2e-3 的损失差 0.14%, 在噪声内, 而梯度峰值明显更低. 归档:
[lr_sweep-2026-11-19.json](../experiments/logs/m4/lr-sweep.json).

### 6.2 三个夜间会话

| 夜 | 步数 | 耗时 h | tok/s | 验证损失(nats) |
| --- | --- | --- | --- | --- |
| 1 | 1–6,000 | 5.91 | 27,718 | 3.2336 |
| 2 | 6,001–12,000 | 5.91 | 27,711 | 3.1250 |
| 3 | 12,001–15,274 | 3.22 | 27,718 | 3.0132 |

合计 15.04 h. 最终检查点为 `out/ckpt_0015274.pt`.

### 6.3 最终评估

| 项目 | 结果 |
| --- | --- |
| 验证损失 | 2.9349 nats/token |
| bit/token | 4.2342 |
| 语料 $H_1$ | 11.8063 bit/token |
| 低于 $H_1$ | 7.5721 bit |
| 评估 token | 1,636,800(固定子集) |

生成样例归档于
[samples-2026-11-22.md](../experiments/logs/m4/samples.md). 样例表现为
局部词组连贯, 但会偏离主题与复述上文; 这与 55 M 参数、1.5 B token 的预算一致.
完整汇总见 [m4-2026-11-22.json](../experiments/logs/m4/final-eval.json).

## 7. M5 提速对照

| 条件 | step time | 吞吐 | 峰值显存 | MFU |
| --- | --- | --- | --- | --- |
| eager | 3.539 s | 27,753 tok/s | 6.16 GB | 0.403 |
| compile | 1.942 s | 50,563 tok/s | 3.93 GB | 0.734 |

step time 降低 45%, 吞吐 1.82 倍, 显存降至 64%; 满足"降低 ≥ 5% 且峰值
≤ 6.5 GB"的判据, 因此启用编译. 两条轨迹在第 500 步的损失差为 0.0043.

逐组件计时(6×1023 前向): 输出层 7.49 ms、注意力 2.44 ms、SwiGLU 1.68 ms、
RMSNorm 0.17 ms、嵌入 0.03 ms. 归档:
[m5-2026-11-22.json](../experiments/logs/m5/compile.json)、
[profile-2026-11-22.json](../experiments/logs/m5/profile.json).

## 8. M6 分类微调

### 8.1 THUCNews(14 类)

数据: 每类 400/120/120, 共 5600/1680/1680, 长度 512, 平均 394 token.

| 变体 | 可训练参数 | 准确率 | macro-F1 |
| --- | --- | --- | --- |
| full | 55,334,414 | 0.9381 ± 0.0010 | 0.9381 ± 0.0009 |
| random | 55,334,414 | 0.9026 ± 0.0031 | 0.9027 ± 0.0030 |
| probe | 7,694 | 0.6808 ± 0.0054 | 0.6802 ± 0.0053 |
| LoRA | 204,302 | 0.8907 ± 0.0030 | 0.8908 ± 0.0030 |

全参微调与随机初始化基线的差距为 0.0354, 大于标准差的较大者 0.0030; 通过.
归档:
[m6-thucnews-2026-11-22.json](../experiments/logs/m6/thucnews.json).

### 8.2 ChnSentiCorp(2 类)

数据: 每类 2000/600/600, 共 4000/1193/1192, 长度 128, 平均 69 token.

| 变体 | 可训练参数 | 准确率 | macro-F1 |
| --- | --- | --- | --- |
| full | 55,328,258 | 0.9150 ± 0.0071 | 0.9150 ± 0.0071 |
| random | 55,328,258 | 0.8624 ± 0.0059 | 0.8623 ± 0.0059 |
| probe | 1,538 | 0.7341 ± 0.0037 | 0.7340 ± 0.0036 |
| LoRA | 198,146 | 0.8680 ± 0.0039 | 0.8680 ± 0.0039 |

差距为 0.0527, 大于标准差的较大者 0.0071; 通过. 归档:
[m6-2026-11-22.json](../experiments/logs/m6/chnsenticorp.json).

### 8.3 两个任务的对照

| 任务 | full | random | 差距 |
| --- | --- | --- | --- |
| THUCNews | 0.9381 | 0.9027 | 0.0354 |
| ChnSentiCorp | 0.9150 | 0.8623 | 0.0527 |

两个任务的随机初始化基线都超过 0.86, 说明 55 M 容量对这两类任务偏充足;
线性探针均明显低于随机初始化全参微调, 收益主要来自微调对骨干的适配.

## 9. M7 推理与 KV cache

600 token prompt, 生成 32 token, 取三次最小值:

| 实现 | 耗时 | 吞吐 |
| --- | --- | --- |
| KV cache | 0.145 s | 220.6 tok/s |
| 整段重算 | 0.489 s | 65.4 tok/s |

加速 3.37 倍. 固定生成 32 token, 扫描 prompt 长度:

| prompt token | KV cache (tok/s) | 整段重算 (tok/s) | 加速比 |
| --- | --- | --- | --- |
| 128 | 228.4 | 194.4 | 1.18 |
| 256 | 229.3 | 125.2 | 1.83 |
| 512 | 221.0 | 70.3 | 3.14 |
| 768 | 209.6 | 49.0 | 4.28 |
| 960 | 193.6 | 39.2 | 4.94 |

缓存路径的吞吐基本不随上下文变化, 整段重算近似按 $1/T$ 下降, 与设计说明
9 节的代价分析一致. 缓存实现与整段重算在相同前缀上的 logits 一致, 由
`tests/test_cache.py` 的 6 项测试保证. 长上下文下缓存本身占用
$2 \times L \times B \times H \times T \times d_h$ 个元素, 960 token 时仍远小于
显存. 归档:
[kv-cache.json](../experiments/logs/m7/kv-cache.json)、
[throughput-vs-context.json](../experiments/logs/m7/throughput-vs-context.json).

## 10. M8 架构消融

每个变体训练 120 步 ($1.18 \times 10^7$ token), 数据顺序、批大小、学习率
调度与验证子集固定, 只替换一个组件. baseline 与 gelu 各跑两个种子
(20261119、20261128); 其余变体只跑第一个种子.

| 变体 | 参数量 | seed 1 | seed 2 | 相对基线 |
| --- | --- | --- | --- | --- |
| baseline | 55,326,720 | 6.5618 | 6.5633 | 0 |
| post_ln | 55,326,720 | 8.2214 | - | +1.6596 |
| layernorm | 55,339,008 | 6.5656 | - | +0.0038 |
| no_rope | 55,326,720 | 6.6875 | - | +0.1257 |
| no_qk_norm | 55,325,184 | 6.6091 | - | +0.0473 |
| gelu | 54,540,288 | 6.3699 | 6.4057 | -0.1919 |
| untied | 72,103,936 | 6.3966 | - | -0.1652 |

baseline 两个种子的差为 0.0015, 因此 0.05 以上的差异可读, 0.004 量级的
`layernorm` 差异不构成结论. 判读:

1. `post_ln` 劣化 1.66, 说明 Pre-LN 的残差直通在本配方下是必要的;
2. `no_rope` 与 `no_qk_norm` 分别劣化 0.126 与 0.047, 与两者稳定注意力的
   设计目的相符;
3. `gelu` 在两个种子上都低于基线 0.16 至 0.19, 但它同时把参数量减少
   0.79 M、把中间维从 1408 增到 2048; 该结果只说明此预算下 GELU 收敛更快,
   不能推出 GELU 结构更优. 主模型仍保留 SwiGLU, 未做长程对照;
4. `untied` 低 0.165, 但参数量多 16.8 M; 解绑带来的容量增量与结构效应
   混在一起, 不作为选型依据.

该实验回答"同预算下哪个组件更快降低损失", 不回答收敛后的最优结构; 主模型
的结构未因本轮结果改动. 归档:
[ablation-seed1.json](../experiments/logs/m8/ablation-seed1.json)、
[ablation-seed2.json](../experiments/logs/m8/ablation-seed2.json).

## 11. M9 可视化

图表只读取检查点与日志, 不参与任何训练决策; 生成命令见
[reproduction.md](reproduction.md) 第 10 节. 全部图片位于
[docs/figures](figures/).

| 图 | 数据来源 | 观察 |
| --- | --- | --- |
| `loss.png` | `out/log.jsonl` | 训练散点与验证折线; 验证损失 3.23 → 2.93 |
| `attention.png` | 最终检查点 | 末层头平均: 首列沉底与对角线邻域 |
| `attention_layers.png` | 最终检查点 | 12 层并排; 浅层以对角线为主, 深层出现首列汇集 |
| `rope.png` | RoPE 表 | 相似度只依赖 $n-m$; 剖线平移后重合 |
| `throughput.png` | M7 基准 | 缓存吞吐近似恒定, 重算按 $1/T$ 下降 |
| `confusion.png` | M6 seed 0 | 14 类对角占优; 股票与财经、科技存在互混 |
| `per_class_f1.png` | M6 三个种子 | 科技(+0.095)、娱乐(+0.052)、家居(+0.051) 提升最大 |
| `ablation.png` | M8 | Post-LN 与去 RoPE 明显劣化; 第二种子以点标出 |

注意力图给出两条可直接引用的结构证据: 位置 0 获得高权重(注意力沉底),
相邻位置权重高于远端(局部性). 逐类 F1 显示提升并不均匀: 时政(+0.006)与
财经(+0.003)上随机初始化基线已接近全参微调, 说明这两类的判别更多依赖
表层词面; 科技、娱乐、家居的提升最大, 与领域语义相关.

## 12. 偏差与限制

1. THUCNews 的分片下载两次受阻, 首次尝试时先用 ChnSentiCorp 跑通流程, 之后
   用并行 + 断点续传补齐主任务; 经过记录在
   [decisions.md](../experiments/logs/decisions.md).
2. THUCNews 变体为 14 类, 与常见的 10 类划分不同.
3. 分类任务偏容易, 迁移结论的强度有限, 已在 8.3 节说明.
4. 编译改变内核数值, 与 eager 的轨迹存在 0.1% 的最终差异.
5. 微批 12/8 在预训练时因输出层 fp32 logits 触发 OOM, 最终取 6×16.
6. 架构消融只训练 120 步, 结论限于同预算的早期行为; `gelu` 与 `untied`
   同时改变参数量, 结构效应与容量效应不可分离.

## 13. 归档索引

原始记录按里程碑分目录. `raw/` 保存 M6 每个变体每个种子的完整输出;
`run-logs/` 保存三次预训练会话的控制台日志.

### M0–M2

| 文件 | 内容 |
| --- | --- |
| [m0/environment.json](../experiments/logs/m0/environment.json) | 环境、bf16 峰值、预算 |
| [m1/data.json](../experiments/logs/m1/data.json) | 数据统计与哈希 |
| [m2/params.json](../experiments/logs/m2/params.json) | 参数量与初始化 |

### M3–M6

| 文件 | 内容 |
| --- | --- |
| [m3/budget-check.json](../experiments/logs/m3/budget-check.json) | 200 步预算复核 |
| [m4/lr-sweep.json](../experiments/logs/m4/lr-sweep.json) | 学习率扫描 |
| [m4/final-eval.json](../experiments/logs/m4/final-eval.json) | 预训练最终评估 |
| [m4/samples.md](../experiments/logs/m4/samples.md) | 生成样例 |
| [m4/nightly.md](../experiments/logs/m4/nightly.md) | 每夜训练记录 |
| [m4/run-logs/](../experiments/logs/m4/run-logs/) | 三次训练会话日志 |
| [m5/compile.json](../experiments/logs/m5/compile.json) | 编译对照与逐组件计时 |
| [m5/profile.json](../experiments/logs/m5/profile.json) | 逐组件耗时 |
| [m6/thucnews.json](../experiments/logs/m6/thucnews.json) | THUCNews 汇总 |
| [m6/chnsenticorp.json](../experiments/logs/m6/chnsenticorp.json) | ChnSentiCorp 汇总 |
| [m6/raw/](../experiments/logs/m6/raw/) | 24 个变体 × 种子输出 |

### M7–M9

| 文件 | 内容 |
| --- | --- |
| [m7/kv-cache.json](../experiments/logs/m7/kv-cache.json) | 600 token 缓存基准 |
| [m7/throughput-vs-context.json](../experiments/logs/m7/throughput-vs-context.json) | 上下文长度扫描 |
| [m8/ablation-seed1.json](../experiments/logs/m8/ablation-seed1.json) | 消融主结果 |
| [m8/ablation-seed2.json](../experiments/logs/m8/ablation-seed2.json) | 消融噪声对照 |
| [decisions.md](../experiments/logs/decisions.md) | 全部偏离与决策 |
