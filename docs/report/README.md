# 总报告

`report.tex` 为总报告源文件, `report.pdf` 为编译产物. 使用 XeLaTeX 编译:

```bash
cd docs/report
latexmk -xelatex report.tex
```

依赖: TeX Live 的 `ctex`(fandol 字体)、`booktabs`、`caption`、`hyperref`.
图片从 `../figures/` 读取, 由 `scripts/visualize.py` 生成.
