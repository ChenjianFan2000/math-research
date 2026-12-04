# 共享相型跳跃的精确消元、导数与实跑验证

本记录对应上传论文《Computation of First Passage of Markov Additive Processes》§6 公式 (6.2)–(6.3) 及 §7 Example 3。代码是 `experiments/ph_kernels.py`，独立实现并实际执行。这里不主张全球首次发现；证明的是相对论文所写算法可以利用的特定结构。

## 1. 共享分布意味着共享矩阵函数

设 $B=[I_m;U]$。Example 3 所有状态的复合 Poisson 跳跃具有相同强度 $\lambda$ 和相同跳幅分布 $J\sim\mathrm{PH}(\alpha,T)$，因此

\[
\widetilde K(U,X)=\lambda B\phi(X),\qquad
\phi(X)=\int_0^\infty \alpha e^{tT}(-T1)e^{tX}\,dt.
\]

无需对每个原状态分别重算相同函数，也无需在外层方程中显式存储所有 PH 辅助未知量。此为精确代数消元，不是改变 PH 分布的拟合或截断。

这**并不等于**把完整 fluid embedding 的 $s\ell$ 个 Markov 状态直接概率合并为 $\ell$ 个；不同目的状态的信息一般仍不可合并。被减少的是数值方程求解中的显式辅助未知量以及重复的矩阵函数运算。

更一般，若跳跃测度可分组为 $\sum_r H_r\,dF_r(t)$，则

\[
\widetilde K(U,X)=\sum_r H_r B\phi_r(X),\qquad
D\widetilde K[\dot U,E]=\sum_rH_r\bigl([0;\dot U]\phi_r(X)+B L_{\phi_r}(X,E)\bigr).
\]

## 2. 星形 PH 的精确有理公式

令 $a_i=r_1^{-i}$、$b_i=(r_2/r_1)^i$，$i=1,\ldots,\ell-1$，$c>0$。论文的未归一化矩阵第一行是 $-(c+\sum a_i),a_1,\ldots$，其他第 $i$ 行只有回到状态零的速率 $b_i$ 与对角元 $-b_i$。

未归一化平均吸收时间可直接解线性方程得到

\[
h=-\alpha\widetilde T^{-1}1=\frac{1+\sum_i a_i/b_i}{c}.
\]

论文以 $T=h\widetilde T$ 把平均跳幅归一为 1。设 $p_i=ha_i,q_i=hb_i,d=hc$，则吸收向量是 $d e_0$。将 Sylvester 方程按相位块拆为 $W_i\in\mathbb R^{m\times m}$ 后，叶相位满足

\[
W_i(q_iI-X)=q_iW_0.
\]

令 $R_i=(q_iI-X)^{-1}$，代入中心相位方程得

\[
\phi(X)=W_0=dA(X)^{-1},
\]

\[
A(X)=(d+\sum_i p_i)I-X-\sum_i p_iq_iR_i
=dI-X\left(I+\sum_i p_iR_i\right).
\]

代码用第二种表达式构造 $A$，避免 $X\approx0$ 时大常数项之间的相减，随后通过线性方程求解得到 $dA^{-1}$。一次函数计算共需要 $\ell-1$ 个移位系统和一个 $A$ 系统，均为 $m\times m$。

### 可解性与结构保持

若 $X$ 是 subgenerator，则 $q_iI-X$ 为非奇异 M 矩阵，故 $R_i\ge0$ 且 $R_i1\le q_i^{-1}1$。由第一种表达式可见 $A$ 为 Z 矩阵，且

\[
A1=(d+\sum_i p_i)1-X1-\sum_i p_iq_iR_i1\ge d1>0.
\]

因此 $A$ 也是非奇异 M 矩阵；$\phi(X)\ge0$、$\phi(X)1\le1$。若 $X1=0$，则 $\phi(X)1=1$。这些结论是精确算术结论；代码允许舍入量级偏离，而没有事后裁剪矩阵元素来隐藏误差。

## 3. 精确 Fréchet 导数

对任意方向 $E$，$DR_i[E]=R_iER_i$，故

\[
L_\phi(X,E)
=\frac1d\phi(X)\left[E+\sum_i p_iq_iR_iER_i\right]\phi(X).
\]

所有 resolvent 与 $\phi(X)$ 均可在同一个 Newton 线性子问题中缓存。导数应用仅需矩阵乘法，不必重新做分解、不用有限差分。该正和表达式还表明：若 $E\ge0$，则 $L_\phi(X,E)\ge0$。

代码中的 `StarPhi(X).F` 是函数值，`.frechet(E)` 是导数应用。存储量为 $O(\ell m^2)$；一次函数计算或一般稠密导数应用为 $O(\ell m^3)$。

## 4. 此星形 PH 还可精确化为超指数混合

取对角相似变换 $D=\operatorname{diag}(1,\sqrt{b_i/a_i})$，则 $S=D^{-1}TD$ 是实对称矩阵，非对角星形连接为 $h\sqrt{a_ib_i}$。设 $Sv_k=-\theta_kv_k$，$\|v_k\|_2=1$。由于变换不改变第零个坐标，跳幅密度等于

\[
\alpha e^{tT}(-T1)=d\sum_k(v_k)_0^2e^{-\theta_kt}
=\sum_kw_k\theta_ke^{-\theta_kt},\quad
w_k=\frac{d(v_k)_0^2}{\theta_k}\ge0,
\]

且 $\sum_k w_k=1$。从而

\[
\phi(X)=\sum_kw_k\theta_k(\theta_kI-X)^{-1},\quad
L_\phi(X,E)=\sum_kw_k\theta_kR_kER_k.
\]

`HyperexponentialPhi` 实现此备选正和核。对于论文 $\ell=10$ 的参数验证很好；如果相位率跨越极端尺度，对称特征值求解器只保证绝对精度，最小 $\theta_k$ 可能失去相对精度，此时优先使用 `StarPhi`。代码未归一化权重来掩盖误差。

## 5. 独立验证实测

环境：Python 3.12.16，NumPy 2.3.5，SciPy 1.17.0；float64；固定随机种子 20261204；BLAS 单线程。验证命令：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 experiments/ph_kernels.py --validate
```

验证使用 $m=5$ 的稠密随机合法 subgenerator，分别考虑 killing=0.13 和 killing=0；原相型 Sylvester 方程逐行独立求解作为参考。导数还通过 $\phi([[X,E],[0,X]])$ 的右上块、并且该大块函数由独立 Sylvester 方法计算进行验证，不只依赖有限差分。

| 检查 | killed | conservative |
|---|---:|---:|
| Star 与独立 Sylvester 函数绝对无穷范数差 | 2.08e-15 | 1.89e-15 |
| $B\phi(X)$ 与逐行原 Sylvester 差 | 3.55e-15 | 1.61e-15 |
| 导数与独立块 Sylvester 相对无穷范数差 | 3.90e-15 | 6.35e-15 |
| 导数与中心差分（步长 1e-5）相对差 | 7.72e-11 | 2.01e-9 |
| Hyperexponential 函数与独立 Sylvester 差 | 2.18e-15 | 2.13e-15 |
| 最大行和 | 0.9262817809491173 | 1.0000000000000002 |

另外在 killed 情形，直接 `quad_vec` 对 $[0,\infty)$ 上矩阵指数积分，`epsabs=1e-12, epsrel=1e-11`，与 Star 相差 4.52e-15；积分器误差估计 1.30e-13。PH 平均跳幅的独立线性求解结果为 0.9999999999999997。

## 6. 必须区别朴素基线与复用 Schur 的强基线

`ph_action_sylvester` 忠实逐行调用 Sylvester 方程，但每行重复做相同的 Schur 分解。仅与其比较容易夸大数学改进，因此另实现 `ph_action_reused_schur`：每个 $X$ 只分解一次 $T$ 和 $X^T$，逐行只用 LAPACK `trsyl` 解三角 Sylvester 方程。

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 experiments/ph_kernels.py --benchmark
```

微基准输入固定为随机合法 $X$、$m=2s/3$、$B=[I;U]$，$U$ 每行和为 0.9，killing=0.01，$\ell=10$。每种方法预热一次后取 7 次墙钟时间中位数。本次实测秒数：

| s | 每行 Sylvester | 复用 Schur | 共享 Star | Star 相对复用 Schur 加速 |
|---:|---:|---:|---:|---:|
| 15 | 0.0017343 | 0.0002011 | 0.0002703 | 0.74 倍 |
| 30 | 0.0052694 | 0.0004653 | 0.0002776 | 1.68 倍 |
| 45 | 0.0143423 | 0.0013580 | 0.0004087 | 3.32 倍 |
| 60 | 0.0395717 | 0.0019817 | 0.0005942 | 3.33 倍 |
| 75 | 0.0556093 | 0.0048022 | 0.0009620 | 4.99 倍 |
| 120 | 0.3479921 | 0.0129653 | 0.0018828 | 6.89 倍 |

最大函数差随规模从 4.31e-15 至 2.70e-14。以上只是内核微基准，不能当作完整求解器加速或原论文表格复现。小规模 Star 可能更慢，且本环境有并行工作造成的计时噪声；正式完整算法实验应重新测量并报告中位数。

## 7. 数学改进的适用边界

1. 共享矩阵函数适用于重复分布，可推广到有限个跳跃分布族；不能对完全不同的每条边 PH 分布凭空共享。
2. 星形消元与超指数正和公式针对 Example 3 的结构，通用 PH 可仍用复用 Schur 或其他矩阵函数算法。
3. 这是精确核改进，单独使用不会改变 Algorithm 2 外层线性收敛阶；要改变收敛阶需配合严格导数 Newton 等外层方法。
4. 所提供导数及结构性结论为外层 Newton 设计提供依据，但不自动构成任意初值下 Newton 全局收敛证明。
