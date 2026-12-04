# MAP首次通过算法：可复现研究包

本子项目研究 Liu、Xue、Zhang 的 *Computation of First Passage of Markov Additive Processes* （Journal of
Scientific Computing 103:81, 2025， [DOI:
10.1007/s10915-025-02892-3](https://doi.org/10.1007/s10915-025-02892-3)）。
项目包含两轮工作：共享PH精确消元、Sylvester预条件Newton与临界守恒降维，以及进一步的Perron谱约束、临界正则性、低秩源方程和精确有理证书。原算法、强化基线、失败案例、完整数值结果都保留。

## 最新研究：Perron约束与低秩源方程

2026年12月4日的进一步研究已纳入 [`research/`](research/README.md)。建议先阅读：

- [进一步研究主报告](research/MAP_Further_Research_ZH.md)：原论文与附件审计、新算法、100位参考及适用边界。
- [完整数学附录](research/MAP_Mathematical_Appendix_ZH.md)：一般Jordan非主谱正则性、临界秩一分解、低秩源方程及严格证书。
- [40项命题与猜想台账](research/Conjecture_Ledger_ZH.md)：22项有条件证明、14项否定、1项数值支持、1项严格证书、2项开放问题。
- [独立审计与失败记录](research/audit/)：保留旧括根策略的371/500失败及修复后500/500验证。
- [原始结果](research/results/)、[谱理论验证](research/spectral/)、[低秩及证书结果](research/frontier/)。

实现包括稳定Perron括根、加权谱约束Newton和低秩源Newton。`r(m−1)`维组合降维给出了条件定理，通用组合求解器尚未实现；任意初值全局收敛、自动多慢模态选择和通用大规模非PH认证仍开放。报告中的“已证”是明确假设下的工作证明，不表示已完成形式化或外部同行评议。

从本子项目根目录运行进一步研究：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 research/run_research.py --quick
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 research/run_research.py --all
```

复用下方相同的依赖版本。完整入口核验仓库清单，并在原附件未提供时明确标注附件比较未执行；数值实验不依赖原论文PDF。重新运行会更新相应结果，建议在独立工作副本中执行。详见[进一步研究的复现与导入说明](research/README.md)。

## 第一轮研究入口

- [完整中文报告](output/MAP_Algorithm_Improvements_ZH.md)：数学推导、算法、实验结果及适用边界。
- [已执行的复现Notebook](Reproduce_MAP_Study.ipynb)：含实际运行输出和收敛曲线。
- [全部82组主比较](output/All_Main_Comparisons.csv)：计时中位数、残差及结构检查。
- [原始实验结果](output/results/)：重复计时、迭代轨迹、解矩阵及验证记录。
- [数学和实现审查](analysis/)：独立推导、临界反例与审查记录。
- [文件校验清单](MANIFEST_SHA256.json)：交付文件的SHA-256与原论文标识。

## 快速开始

在仓库根目录先进入本子项目。Python 3.12，安装 `requirements.txt`。为复现计时应显式设置线程数：

```bash
cd map-first-passage
python3 -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 experiments/map_solvers.py
```

这会运行15状态例3的小型比较。`Reproduce_MAP_Study.ipynb` 是同一实验的小型交互入口，需把Notebook与
`experiments/`、`analysis/`、`output/`
放在同一目录。Notebook各代码格已通过Python实际执行并保留输出；交互打开需自行安装Jupyter。无需Jupyter即可运行所有`.py`脚本。后续命令都从本子项目根目录执行。

## 全部主实验

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 experiments/run_benchmarks.py --suite paper --repeats 5
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 experiments/run_benchmarks.py --suite nearcritical --repeats 3
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 experiments/run_benchmarks.py --suite nonph --repeats 3
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 experiments/run_benchmarks.py --suite random --repeats 3
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 experiments/run_benchmarks.py --suite ablation --repeats 3
```

主比较共82个模型—算法组合、296次计时。全部输入由代码中的固定参数/种子生成，无外部数据下载。原始计时以JSON中的 `details.*.timings`
为准，CSV为中位数汇总。运行时间随CPU与BLAS变化。`reference_error`是算法之间差异，不是严格前向误差。

`paper`与`nearcritical`的最初元数据把Newton未记录的ADDA总步数填成0；最终已改成null并注明两次ADDA热启动。计时、迭代曲线、残差、解均未改动。

## 临界、反例、导数验证

```bash
python3 analysis/critical_scalar.py
OPENBLAS_NUM_THREADS=1 python3 analysis/critical_mixed.py
OPENBLAS_NUM_THREADS=1 python3 analysis/boundary_audit.py
OPENBLAS_NUM_THREADS=1 python3 analysis/embedding_typo_audit.py
OPENBLAS_NUM_THREADS=1 python3 experiments/frozen_preconditioner.py
OPENBLAS_NUM_THREADS=1 python3 experiments/ph_kernels.py --validate
OPENBLAS_NUM_THREADS=1 python3 experiments/critical_continuation.py
OPENBLAS_NUM_THREADS=1 python3 experiments/critical_continuation.py \
  --fluid-comparison --output analysis/critical_fluid_comparison.json
OPENBLAS_NUM_THREADS=1 python3 experiments/validate_results.py
python3 experiments/build_figures.py
```

`critical_continuation_results.json`明确保留失败初值；`ablation.json`保留预条件Newton在例2某规模变慢的结果。没有把这些观察删去。

## 文件结构

- `experiments/map_solvers.py`：原文ADDA/Algorithm2、正确缩放的流体嵌入、原残差、精确JVP、Newton-Krylov。
- `experiments/ph_kernels.py`：共享星形PH精确函数、导数、独立Sylvester和缓存Schur基线。
- `experiments/frozen_preconditioner.py`：缓存Schur的冻结导数Sylvester逆。
- `experiments/critical_continuation.py`：正杀死率初始化与临界守恒修正，含失败记录。
- `analysis/`：数学证明、独立审查、精确/80位参考反例。
- `output/results/`：CSV、完整JSON轨迹、解矩阵NPZ。
- `output/figures/`：由测量数据生成的PNG及矢量PDF。
- `output/All_Main_Comparisons.csv`：82组主结果合表。
- `MANIFEST_SHA256.json`：交付文件的SHA-256校验值。

本包不包含上传的原论文PDF；其DOI及SHA-256在清单中。所有实现均由公式重新编写，不是作者代码。第一轮未解决的一般临界受限Jacobian问题，在进一步研究中给出了明确谱分离条件下的论证；一般跳跃族的可扩展端到端认证和多初值全局保证仍未完成，范围以最新报告为准。

## 重新打包

保留现有Notebook的实际运行输出并重建清单、CSV合表和ZIP（包含进一步研究目录）：

```bash
python3 experiments/package_results.py --reuse-notebook
```

不加 `--reuse-notebook` 时会重新执行Notebook中的小型实验。原论文PDF缺失时，重打包会从已有清单保留其SHA-256。 重打包产生的ZIP位于
`output/MAP_Reproducible_Research.zip`，不需要重复提交到Git。

## 导入与许可

本子项目于2026年12月4日从已完成的研究包导入。发布时保留数值实验结果、图表与Notebook输出； 仅完善入口说明和重打包脚本的可迁移性。计算环境及时间样本以各结果JSON中的记录为准。
同日追加进一步研究：保留研究数据、证书与失败快照，适配源码导入路径及可选附件审计，并将全部成果纳入清单与重打包入口；数学和数值求解公式未因发布而改变。 代码与研究材料遵循仓库的
[许可说明](https://github.com/ChenjianFan2000/math-research/blob/main/LICENSE)：原创软件使用MIT，原创研究文字与图表使用CC
BY 4.0。 上述论文及依赖库保留各自的权利和许可；本项目不包含原论文全文。
