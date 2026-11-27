"""命令行入口: 数据管线.

真正的逻辑在 `src.data.prepare`; 本文件只负责把命令行参数转交给它, 便于
`python -m scripts.prepare` 运行 (见 README 第 2 节的运行约定).
"""

import sys

from nanolm.data.prepare import main

if __name__ == "__main__":
    sys.exit(main())
