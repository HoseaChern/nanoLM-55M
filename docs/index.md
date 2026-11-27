# 文档入口

本目录记录一个已完成项目的设计、复现步骤与实验记录. 所有命令以
`DeepLearning/Transformer/` 为工作目录, 并以 `uv run --project ../..` 使用
工作区根环境.

## 阅读路径

| 目的 | 文档 |
| --- | --- |
| 了解系统与每项选择的依据 | [design.md](design.md) |
| 从零复现数据、训练与微调 | [reproduction.md](reproduction.md) |
| 核对实测数值、判据与偏差 | [experiments.md](experiments.md) |
| 排查环境或运行故障 | [troubleshooting.md](troubleshooting.md) |
| 查文献 | [references.md](references.md) |

依赖关系为 `design → reproduction → experiments`; `troubleshooting` 与
`references` 可随时查阅.

## 文档约定

1. 可执行命令只出现在 `reproduction.md`, 其他文档通过锚点引用.
2. 数值的唯一来源是 `../experiments/logs/` 下的归档文件, `experiments.md`
   负责汇总并链接到对应文件.
3. 机器相关参数集中在 `reproduction.md` 的环境一节, 换机时只改该处.
4. 项目顶层说明见 `../README.md`, 英文版为 `../README_EN.md`.
5. `../experiments/logs/decisions.md` 写于项目进行期间, 其中"计划书 X 节"指
   拆分前的 `Plan.md`; 对应主题在 [design.md](design.md) 与
   [reproduction.md](reproduction.md) 中查找.
