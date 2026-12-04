# 新 Perron 锚定方案的独立复核与反例驱动修正

本文件针对本次新写的 `research/src/perron_anchor.py`，与既有附件审计 `audit_zh.md` 分开记录。审阅过程中曾找出失败，随后由主实现者修改主代码；原失败记录仍保存。本文不主张完成新算法的任意初值全局收敛证明。

## 1. 精确数学关系成立的前提

使用有限、保守、不可约的调制生成元 $Q$；非负向下跳跃矩阵 $B$；物理残差中的 $C$ 与构造矩阵指数的 $Q$ 满足

$$C+B=Q-qI.$$

令 $\phi(-\theta)$ 为跳幅 Laplace 变换，

$$K(\theta)=Q+\theta\operatorname{diag}(\mu')
+\tfrac12\theta^2\operatorname{diag}(\sigma^2)
+B[\phi(-\theta)-1].$$

对 $\theta\ge0$，$K(\theta)$ 是不可约 Metzler 矩阵。在论文模型的非退化上行假设下，其 Perron 特征值 $\psi(\theta)$ 是凸函数，$q>0$ 时方程 $\psi(\theta)=q$ 有唯一正根；$q=0,\kappa<0$ 时取非零正根；$q=0,\kappa\ge0$ 时目标为零根。

近临界稳定 Schur 标量推导还使用 $Q1=0$、$\pi Q=0$、$\pi1=1$。其“精确”关系是精确数据和精确算术的陈述。把任意非零行和小于 $10^{-12}$ 的矩阵当成严格保守模型、或把任意小计算漂移当成严格零漂移，不足以支持远低于该误差尺度的相对精度主张。

`known_kappa` 必须来自该同一模型的解析信息（例如明确的有理临界构造），不能用于强迫一个本来非临界的输入变成临界。若它与真实 $\pi A_01$ 相差 $\delta\kappa$，稳定标量会被人为扰动约 $\theta\delta\kappa$。

## 2. 稳定 Schur 标量的独立推导

令跳幅均值为 $\mu_J$，定义

$$d_2(\theta)=\frac{\phi(-\theta)-1+\mu_J\theta}{\theta^2},\quad
A_0=\operatorname{diag}(\mu')-\mu_J B,\quad
A_2(\theta)=\tfrac12\operatorname{diag}(\sigma^2)+d_2(\theta)B.$$

于是 $K(\theta)=Q+\theta A_0+\theta^2A_2(\theta)$。对 PH 分布，令 $R_\theta=(\theta I-T)^{-1}$，则

$$\phi(-\theta)=1-\theta\alpha R_\theta1,\qquad
d_2(\theta)=\alpha R_\theta(-T)^{-1}1.$$

第二式来自 resolvent 恒等式，避免了两个接近 1 的数相减；代码实现正确。

记 $A=A_0+\theta A_2$，解边框系统

$$\begin{bmatrix}K(\theta)-qI&-1\\\pi&0\end{bmatrix}
\begin{bmatrix}v\\\eta\end{bmatrix}
=\begin{bmatrix}-A1\\0\end{bmatrix}.$$

令 $h=1+\theta v$。则 $\pi h=1$，且

$$[K(\theta)-qI]h=[\theta\eta-q]1.$$

左乘 $\pi$ 并使用 $\pi v=0$ 得

$$\eta=\kappa+\theta b(\theta,q),\quad
b=\pi[A_2 1+A v],\quad
\kappa=\pi A_01.$$

因此求根标量

$$r(\theta,q)=\theta[\kappa+\theta b(\theta,q)]-q$$

和代码一致。这是边框 Schur 消元的精确形式，不是把二阶展开当成精确模型。$b$ 本身依赖 $\theta,q$。

## 3. 原始括根猜想被反例否定

第一版实现不断把右端点倍增，直到同时得到 $r>0$ 与 $h>0$，然后直接在该区间对原始 Schur 标量使用 Brent。边框系统在远离根的区域可能出现极点；越过极点后只检查远端的正性，不能保证根区间内标量连续。

用固定种子 `2026120442` 构造 500 个合法、保守、不可约的 3/6 态 Exp(1) MAP。跳跃同时包含切换跳跃和独立 Poisson 跳跃，率及速度跨约三个数量级，$q\in[10^{-6},10^2]$。独立直接 Perron 特征值求根全部存在。

第一版有 **371/500** 失败：358 次无法括根，13 次落到非正特征向量分支。这直接否定了“局部 Schur 标量加简单倍增能自动成为全局根求解器”的猜想。原始数据保存在 `perron_stable_only_failures.json`，相应旧实现快照为 `perron_anchor_before_bracket_repair.py`；执行 `python research/audit/perron_audit.py --legacy` 可用旧实现重新搜索，并保存到独立的 legacy 结果文件。

首个反例的 $q=5.7767275582$，正确 $\theta=165.8648708289$；其完整矩阵参数已保留在 JSON 中，不依赖手工转录。

## 4. 正向量符号保护定理与实现修正

**命题（精确算术，单一目标正根）。** 假定目标 $\theta_*$ 为上述 Perron 正根。在任意 $0<\theta<\theta_*$，$qI-K(\theta)$ 为非奇异 M 矩阵，边框系统可逆，并且边框构造的 $h$ 严格正、$r<0$。在边框系统可解且 $h>0$ 的任意 $\theta>0$，有

$$\operatorname{sign}r(\theta,q)=\operatorname{sign}[\psi(\theta)-q].$$

**证明。** 记 $B_\theta=K(\theta)-qI$。根左侧 $B_\theta$ 是 Hurwitz Metzler 矩阵，所以 $B_\theta^{-1}<0$。归一化的解可写为

$$h=\frac{B_\theta^{-1}1}{\pi B_\theta^{-1}1}>0,
\qquad r=\frac1{\pi B_\theta^{-1}1}<0.$$

其分母严格负，故边框系统不能在根左侧奇异。当 $h>0$ 且 $B_\theta h=r1$ 时，Collatz–Wielandt 上下界把 $\psi(\theta)-q$ 夹在各个 $r/h_i$ 之间，故符号等于 $r$。证毕。

**算法含义。** 遇到非正 $h$ 或精确边框奇异，应该把该点视为根的右侧，收缩区间；不能继续盲目增大右端。$q=0,\kappa<0$ 时用 $r/\theta=\kappa+\theta b$ 的符号，避免平凡零根。边框求解的浮点失效仍需要额外检查；将所有数值失败机械视为精确极点不是一个舍入误差定理。

独立原型 `schur_sign_guard.py` 先验证了这一修正：相同 500 个模型全部通过，377 个实际触发符号保护。随后主代码加入了正向量保护、二分保底、候选根正性和稳定标量相对残差终验，以及真实的直接谱求根 fallback；fallback 明确记录原因，不宣称它在二重零根附近也有相同相对精度。

对修复后主代码再次独立运行同一 500 个模型：

| 指标 | 结果 |
|---|---:|
| 成功数 | 500/500 |
| 使用稳定 Schur 路线 | 500 |
| 实际直接谱 fallback | 0 |
| 最多二分步数 | 55 |
| 与独立直接特征值求根最大相对差 | $6.413\times10^{-10}$ |
| 原特征方程最大绝对残差 | $1.089\times10^{-12}$ |

最大相对差不是已知真值误差；直接特征值法在小 $q$ 时本身受消减影响。以上是标量根算法的验证，不能写成 500 个完整矩阵首次通过问题均已被新的 Newton 解出。

## 5. 加权仿射约束及误差预算

令 $h_* = h_{1:m}$、$h_d=h_{m+1:s}$。若 $K(\theta)h=qh$，且

$$Xh_*=-\theta h_*,\qquad Uh_*=h_d,$$

那么 $P(U)h_*=h$、$\phi(X)h_*=\phi(-\theta)h_*$，逐项代入即得

$$F(U,X)h_*=[K(\theta)-qI]h=0.$$

取 $N^\top N=I,N^\top h_*=0$，在该仿射流形上解 $F(U,X)N=0$ 与完整方程严格等价。代码的正交坐标重构是正确的。

若冻结的是近似谱对，令 $r_h=[K(\theta)-qI]h$。即使缩减 Newton 把 $FN$ 解到精确零，仍只能得到

$$F=r_h\frac{h_*^\top}{\|h_*\|_2^2},\qquad
\|F\|_\infty=\|r_h\|_\infty\frac{\|h_*\|_1}{\|h_*\|_2^2}.$$

所以约束 Newton 无法修复所冻结谱对的误差。完整原残差终验不可省略，谱对容差应与目标残差及权重尺度联动。该恒等式还给出了独立的可实现检查；本次随机测试中的矩阵恒等式误差约 $8.15\times10^{-16}$。

## 6. 受限冻结逆确实精确，但有必要条件

对方向 $E h_*=0,Vh_*=0$，令 $Z=[0;V]$。因为 $Xh_*=-\theta h_*$，

$$\mathcal A'[V,E]h_*
=DP(XE+EX)h_*-R(ZX+PE)h_*+CZh_*=0.$$

若**完整冻结导数 $\mathcal A'$ 可逆**，它把维数同为 $s(m-1)$ 的相应零加权行和子空间双射到自身。因此把缩减右端扩展为 $G=\widehat G N^\top$、使用完整 Sylvester 逆、再右乘 $N$，就是受限冻结导数的精确逆。它不是仅有经验意义的投影预条件器。本次独立回代相对误差为 $1.19\times10^{-15}$。

上述可逆性不能自动省掉。取两态纯 Brownian、无跳跃的临界模型

$$Q=\begin{bmatrix}-1&1\\1&-1\end{bmatrix},\quad
\mu'=0,\quad\sigma^2=(1,1),\quad q=0.$$

精确目标为 $X=Q$，完整冻结导数 $E\mapsto(XE+EX)/2$ 奇异，但受限到 $E1=0$ 后可逆。第一版主算法从 $0.8Q$ 出发使用默认完整 Sylvester 预条件器会抛 `TRSYL info=1`；禁用预条件器或使用稠密缩减 Jacobian 都在 4 步收敛，误差 $2.00\times10^{-15}$、残差 $4.22\times10^{-15}$。原失败及成功对照见 `frozen_inverse_singular_boundary.json`。主算法随后加入失败时的无预条件缩减线性求解；再次独立执行，默认选项也在 4 步得到相同精度，4 次预条件回退均明确记载于 `frozen_inverse_singular_boundary_after_repair.json`。专门实现奇异 Sylvester 的商空间逆仍可作为进一步优化。

## 7. 原创性应如何定位

本次得到的具体组合有研究价值：原 MAP 积分方程的加权仿射降维、临界稳定标量求根、正向量符号保护、精确受限 Sylvester 预条件及相应非奇异理论。以下基本思想已有明确前例，不能单独作为全球首次主张：

- MAP 首次通过矩阵的非线性谱与 Jordan 链刻画：D'Auria 等 (2010)，见 `audit_zh.md`。
- 临界/近临界不变子空间 shift：Guo–Iannazzo–Meini (2007)，Iannazzo–Poloni (2013)。
- 非线性特征值的 invariant pair Newton：Kressner (2009), *A block Newton method for nonlinear eigenvalue problems*, DOI [10.1007/s00211-009-0259-x](https://doi.org/10.1007/s00211-009-0259-x)，[机构作者稿](https://www.sam.math.ethz.ch/sam_reports/reports_final/reports2009/2009-05_fp.pdf)。
- 在原非线性方程上进行 invariant pair deflation：Effenberger (2013), *Robust Successive Computation of Eigenpairs for Nonlinear Eigenvalue Problems*, DOI [10.1137/120885644](https://doi.org/10.1137/120885644)，[机构作者稿](https://www.epfl.ch/labs/mathicse/wp-content/uploads/2018/10/27.2012_CE.pdf)。

谱锚定消除了特定临界模态，并不保证当 $Q$ 接近可约、其他谱间隙趋零、权重动态范围极大或模型维数增长时仍有统一条件数界。新理论的每个一致性结论必须声明固定模型/谱间隙/参数区间等条件。
