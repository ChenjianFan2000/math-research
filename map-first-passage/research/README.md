# MAP首次通过：进一步数学与算法研究

研究日期：2026-12-04。本目录保存原论文和附件审计、新算法实现、明确假设下的工作证明、40项研究命题、100位参考、精确有理证书及失败记录。

## 阅读顺序

1. [主报告](MAP_Further_Research_ZH.md)：结论、数学推导、实验数据和适用边界。
2. [数学附录](MAP_Mathematical_Appendix_ZH.md)：谱理论、一般Jordan正则性、低秩源方程和严格证书。
3. [命题与猜想台账](Conjecture_Ledger_ZH.md)：40项问题的结论、边界及证据路径。
4. [独立审计](audit/)：原附件及新算法审计、旧括根策略的失败快照和修复后验证。

“已证”指给出了明确假设下的工作证明；“严格证书”指精确有理区间验证。随机数值实验不替代一般性证明。通用全局Newton、多慢模态自动选择和大规模非PH端到端认证仍未完成；`r(m−1)`维组合降维已有条件定理，通用组合求解器尚未实现。

## 项目结构与来源

本目录集成在既有 `map-first-passage/` 项目中，直接复用其 `experiments/`、`analysis/`、`output/`；不另复制一套基线。原研究报告中的
`baseline/` 指当时独立保存的基线包，其内容在当前项目中对应上述目录。原始58文件审计结果保留在
`audit/audit_results.json`，发布前基线版本的文件摘要可从Git历史追溯。

本轮数值结果、图表、证书、失败模型及修复前源码均保留。导入只调整项目路径、附件缺失时的审计状态以及文档入口；修复前源码
`audit/perron_anchor_before_bracket_repair.py` 保留原字节，由审计入口补充当前基线的导入路径。

原论文标识为 [DOI:10.1007/s10915-025-02892-3](https://doi.org/10.1007/s10915-025-02892-3)，其SHA-256记录在项目根
[MANIFEST_SHA256.json](../MANIFEST_SHA256.json)。公开仓库不包含论文PDF、提取全文或原页截图。审计记录中提到的 `paper_p21.png`
是原论文流体嵌入部分的本地核对截图，参见原文式(6.4)–(6.5)。该说明保留来源定位，不表示截图已公开。

既有改进说明和比较CSV分别位于
[output/MAP_Algorithm_Improvements_ZH.md](../output/MAP_Algorithm_Improvements_ZH.md) 与
[output/All_Main_Comparisons.csv](../output/All_Main_Comparisons.csv)。完整审计在缺少原始 `upload/`
附件时将对应比较标记为未执行，仍可检查项目文件清单、保存的数值结果、算子及导数。

## 复现

使用项目根 [requirements.txt](../requirements.txt) 的固定版本；原运行环境记录在
[results/environment.json](results/environment.json)。从 `map-first-passage/` 运行：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 research/run_research.py --quick
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 research/run_research.py --all
```

快速入口重做100位对照、近临界扫描、反例、谱结构验证、五份证书复核、图表和主报告。完整入口另做保存数据审计、500个谱根压力测试、30个随机谱约束矩阵问题、规模与漂移分支、120个低秩随机模型及16个非线性源模型。代码不会联网或自动安装依赖。

独立复核已保存的五份严格证书：

```bash
python3 research/frontier/verify_certificates.py
```

复现旧括根策略的失败记录：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 research/audit/perron_audit.py --legacy
```

原研究的快速入口执行记录见
[results/reproduction_quick.log](results/reproduction_quick.log)。这些日志记录原研究环境和计时；其中临时路径只标识当时运行位置。不要把它们解释为本次GitHub导入后的新计时。

所有随机种子及原始运行结果已保存。秒数受硬件和负载影响；比较时优先检查分支、原方程残差、加权约束、独立参考前向误差及严格证书。再次执行会改写相应结果，因此运行后的新结果自然不再匹配交付时清单。建议在独立工作副本中复现。

## 重新打包与完整性

从项目根运行下述命令，可保留已执行Notebook的输出，重建包含两轮成果的清单与ZIP：

```bash
python3 experiments/package_results.py --reuse-notebook
```

生成 `output/MAP_Reproducible_Research.zip` 和项目根
`MANIFEST_SHA256.json`。原论文缺失时，重打包从已有清单保留其SHA-256。ZIP不重复提交到Git；文件夹中的源码、完整结果及图表就是可审阅和可复现的交付。

## 许可

原创代码和研究材料沿用[仓库许可](../../LICENSE)：软件MIT，原创研究文字与图表CC BY 4.0；原论文及依赖库保留各自权利。文献对照不构成全球优先权认定。
