"""pytest 的导入根标记.

本文件存在的唯一目的: 让 pytest 在收集测试时把 `DeepLearning/Transformer/`
加入 `sys.path`, 从而测试与脚本可以使用 `from nanolm.models...` 形式的导入.
本文件不含测试, 也不应包含任何逻辑.
"""
