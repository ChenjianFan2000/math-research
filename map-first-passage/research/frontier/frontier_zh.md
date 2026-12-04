# 进一步研究：低秩跳跃反馈、单调内迭代与可验证前向误差

日期：2026-12-04。此文件是针对用户提供论文及改进包的进一步研究分支。所有数值来自本次实际执行。本文把代数定理、带假设的收敛结论、计算机辅助证明、数值证据和已推翻猜想严格区分。本文没有建立一般 MAP 的全局收敛定理，也不以有限检索主张全球首次。

## 1. 本分支的结论

**最可靠的新增成果有两项。** 第一，跳跃机制的共同列空间决定了原积分方程的有效反馈维数：原来有 $sm$ 个未知量的系统，在选定冻结方程解分支后，可精确化成 $rm$ 个非线性源变量；Newton 修正及原外迭代的全部非零局部谱也由 $rm$ 维小系统决定。这里的 $r$ 是跳跃强度矩阵的共同因子宽度，允许多种不同跳幅分布，也允许非 PH 分布。第二，已经用完全有理区间运算，给临界三态混合 MAP 的约束解建立真正的存在、局部唯一性和前向误差证书：交付的 binary64 参数到精确解的最大元素误差不超过 **$7.58\times10^{-17}$**。

低秩消元具有明确适用条件。它不能保证比矩阵自由 Newton–GMRES 更快；本次 60 状态双分布模型中，显式构造小核心反而慢约 4.75 倍。保留这个负面结果很重要：它表明“线性方程维度变小”与“总计算时间减少”是不同命题。

代码入口：`lowrank_map.py`、`run_frontier.py`、`run_source.py`、`rational_certificate.py`。数据入口：`frontier_results.json`、`source_newton_results.json`、`rational_certificates.json`、`critical_rational_certificate.json`。

## 2. 从共享分布进一步到共享反馈空间

用附件中的符号 $y=(U,X)$、$P=[I_m;U]$。以下先按论文的 $H^{-1}$ 行缩放，将原方程写成

$$F(y)=A_0(y)+J(y)=0,\qquad
J(y)=\sum_{a=1}^k B_a^{(n)}P\phi_a(X),\qquad
\phi_a(X)=\int_0^\infty e^{zX}\,dF_a(z).$$

$B_a^{(n)}=H^{-1}B_a$。设有一个共同因子

$$B_a^{(n)}=L R_a,\qquad L\in\mathbb R^{s\times r},\quad R_a\in\mathbb R^{r\times s}.$$

定义源变量矩阵及固定线性映射

$$g(y)=\sum_a R_aP\phi_a(X)\in\mathbb R^{r\times m},\qquad
\mathcal K(W)=LW.$$

那么 $J(y)=\mathcal K g(y)$。这种分解不需要所有跳幅有相同分布；不同分布仅改变 $g$。若每族各有 $B_a^{(n)}=L_aR_a$，总可拼接 $L=[L_1,\ldots,L_k]$，此时 $r\le\sum_a r_a$。若不同族共享左因子，还能进一步减少 $r$。

代数上可以取 $r=\operatorname{rank}[B_1^{(n)}\ \cdots\ B_k^{(n)}]$。**需要正性证明时，必须有非负因子 $L,R_a$；普通秩分解可能带符号，非负因子宽度也可能大于普通矩阵秩。** 本实现只合并完全相同的左因子列，没有通过数值截断改变模型。

### 定理 1：精确 Jacobian 秩界

设 $g$ 可 Fréchet 微分，$\mathcal H=g'(y)$。则

$$J'(y)=\mathcal K\mathcal H,\qquad
\operatorname{rank}J'(y)\le rm.$$

**证明。** 输出 $J'(y)[h]=L\mathcal H[h]$ 的每列都属于 $\operatorname{range}L$；这是一至多 $rm$ 维的矩阵子空间。公式直接求导得到。证毕。

注意：这不是说“完整 Jacobian 只有低秩”，而是说相对于已能用 Sylvester 方程求逆的冻结部分，**非线性跳跃反馈的修正具有低秩**。

### 定理 2：Newton 的精确小核心

设 $\mathcal L_0=A_0'(y)$ 可逆，定义

$$A=-\mathcal L_0^{-1}\mathcal K,\qquad C=\mathcal H A,\qquad
b=-\mathcal L_0^{-1}F(y).$$

则 $F'(y)$ 可逆当且仅当 $I_{rm}-C$ 可逆。Newton 方向满足

$$\boxed{\delta=b+A(I-C)^{-1}\mathcal H b.}$$

**证明。** $F'=\mathcal L_0(I-A\mathcal H)$。令 $z=\mathcal H\delta$，则
$\delta=b+Az$，故 $(I-\mathcal HA)z=\mathcal H b$。代回即得公式。可逆性的等价由 $I-AB$ 与 $I-BA$ 的标准消元恒等式得到，也可分别由上述构造证明。证毕。

本算法使用附件的 Sylvester 逆求 $b$ 及 $A$ 的列，不构造 $(sm)\times(sm)$ 稠密 Jacobian。存储显式 $A$ 仍需 $O(sm\,rm)$，因此不能忽视构造与存储它的代价。

### 定理 3：慢模态全部在小核心中

矩阵 $A\mathcal H$ 与 $C=\mathcal H A$ 具有相同的非零特征值，包括代数重数。并且

$$\det(I_{sm}-A\mathcal H)=\det(I_{rm}-C).$$

在目标解 $y_*$，论文 Algorithm 2 的局部导数正是 $T'(y_*)=A\mathcal H$。因此原算法所有非零慢模态均可在小核心 $C$ 中观察。这个外迭代导数等式只在固定点成立；不能把每个非解 Newton 点的 $A\mathcal H$ 都叫作原外迭代在该点的导数。

**证明。** 若 $\lambda\ne0$，$A\mathcal H v=\lambda v$ 蕴含 $\mathcal H v\ne0$ 且 $\mathcal H A(\mathcal H v)=\lambda\mathcal H v$；逆向用 $A$。广义特征空间同理，或直接用块行列式恒等式。原外迭代在解处的公式由隐函数定理给出。证毕。

### 推论：精确算术下 Krylov 的维数界

对左预条件系统 $(I-A\mathcal H)\delta=b$，任意 Krylov 向量均属于
$\operatorname{span}\{b\}+\operatorname{range}A$，故无重启 GMRES 在无奇异性及精确算术下至多 $rm+1$ 步终止。实际浮点误差、重启及不同停止范数会改变观测步数；这不是任意机器上的硬性计时保证。

## 3. 不只缩小线性系统：原非线性未知量也可精确减少

设对源参数 $w$，冻结 LQME 的选定解分支 $\Psi(w)$ 满足

$$A_0(\Psi(w))+\mathcal K w=0.$$

这里可以直接使用论文 Algorithm 1/ADDA。需要该分支在所讨论区域内存在、被一致选择；不能忽略原方程可能有其他代数分支。

### 定理 4：精确非线性源方程

在上述分支上，原方程与下式一一对应：

$$\boxed{w=g(\Psi(w)),\qquad y=\Psi(w).}$$

在 $\mathcal L_0$ 可逆的点，

$$\Psi'(w)=-\mathcal L_0^{-1}\mathcal K=A,\qquad
[g\circ\Psi]'(w)=\mathcal HA=C.$$

因此可以只在 $rm$ 个源变量中做 Newton：

$$[I-C_k]\Delta w_k=g(\Psi(w_k))-w_k.$$

**证明。** 若 $F(y)=0$ 且 $y$ 位于选定分支，取 $w=g(y)$ 即有 $y=\Psi(w)$。反过来将固定点关系代回冻结方程即得 $F(y)=0$。导数由隐函数定理和链式法则给出。证毕。

此方法与完整 $y$-Newton 的迭代点一般不同：源变量更新后通过非线性内求解恢复 $y$，而完整 Newton 只使用恢复映射的切线。两者具有相同目标及相关的局部线性系统，不能宣称每步输出完全相等。

**实现范围。** `source_newton` 从 $w_0=0$ 开始，每步用 ADDA 解冻结方程，再解小核心 Newton。16 个新模型（种子 202614000–202614015，$s=3,6,9,15$；单指数、指数+Erlang、定长+星形 PH）全部在 3–7 次源 Newton 更新内收敛。最大独立原残差 $4.04\times10^{-13}$，与完整 Newton 的最大矩阵无穷范数差 $2.31\times10^{-12}$。这是算法一致性证据，不是已知精确真值的前向误差。

### 定理 4B：源空间与 Perron 约束可以同时精确降维

本项目另一个研究分支建立的谱约束可写为

$$Xh_b=-\theta h_b,\qquad P h_b=h,$$

其中 $h_b\in\mathbb R^m$ 严格正，$h\in\mathbb R^s$ 为已知正向量，且满足原模型的谱核方程。按本节所有量使用同一行缩放的约定，该核方程等价于

$$A_0(y)h_b+L c_h=0,\qquad
c_h:=\sum_a R_a h\,\phi_a(-\theta),$$

对所有满足上述谱约束的 $y$ 成立。这里 $c_h\in\mathbb R^r$ 是一个已知向量。

设受限冻结方程 $A_0(y)+Lw=0$ 在谱约束流形上有选定局部分支 $\Psi_{\mathcal C}(w)$，其受限冻结 Jacobian 可逆。那么约束原方程局部等价于

$$\boxed{w=g(\Psi_{\mathcal C}(w)),\qquad w h_b=c_h.}$$

源未知维数从 $rm$ 进一步变成 $r(m-1)$。若使用逐族源 $w_a=R_aP\phi_a(X)$，则相应约束为
$w_a h_b=R_a h\phi_a(-\theta)$，合并共同左因子后的公式就是上式。

**证明。** 由函数演算，$\phi_a(X)h_b=\phi_a(-\theta)h_b$，从而
$g(y)h_b=\sum_aR_aPh_b\phi_a(-\theta)=c_h$。所以 $g$ 将谱约束流形映入已知源仿射空间。反过来，对任何满足 $w h_b=c_h$ 的源，冻结残差右乘 $h_b$ 等于 $A_0(y)h_b+Lc_h=0$，故去掉一列对应的线性冗余后，受限方程是方形系统。受限冻结 Jacobian 可逆给出隐函数定理要求的局部分支。随后完全沿用定理 4 的双向代入，即得局部等价。每一源行有一个非零线性约束，所以维数恰降 $r$。证毕。

切向量满足 $E h_b=0$、$Z h_b=0$，因此 $L_{\phi_a}(X,E)h_b=0$，$g'(y)$ 与受限冻结逆都在加权零和切空间间映射。相应 Newton 小核心及非零谱理论也可以在 $r(m-1)$ 维空间重写。

**实现状态：此组合定理已证明，通用组合算法尚未实现。** 现有 `source_newton` 使用无约束 ADDA 恢复 $\Psi$，不能据此宣称它对每个源参数自动保持 Perron 约束。定理 4B 需要一个真正的受限恢复器以及所选分支的局部可逆性；正性或全局收敛也需另证。

## 4. 正性不是范数残差能够替代的

对 $U\ge0$、Metzler 的 $X$ 和分量非负方向，$\phi_a(X)\ge0$，且 $L_{\phi_a}(X,E)\ge0$。所以在 $L,R_a\ge0$ 时，$\mathcal K,\mathcal H$ 是非负线性算子。

### 定理 5：小核心给出的单调 Newton 充分条件

假设 $-\mathcal L_0^{-1}\ge0$、$L,R_a\ge0$ 且 $\rho(C)<1$，那么

$$-F'(y)^{-1}=(I-A\mathcal H)^{-1}(-\mathcal L_0^{-1})\ge0.$$

若另外 $y\le y_*$、$F(y)\ge0$，且 $F$ 沿分量非负方向具有非负二阶余项，则完整 Newton 保持

$$y\le y+\delta\le y_*,\qquad F(y+\delta)\ge0.$$

**证明。** $A\ge0$、$\mathcal H\ge0$，非零谱等价给 $\rho(A\mathcal H)=\rho(C)<1$。故 Neumann 级数 $(I-A\mathcal H)^{-1}=\sum_{j\ge0}(A\mathcal H)^j$ 非负。然后对 $F(y_*)$ 和 $F(y+\delta)$ 写带符号的 Taylor 余项，得到上述不等式。证毕。

“$-\mathcal L_0^{-1}\ge0$”不是可以默默删除的假设。由于冻结导数在可行域内是 Metzler 算子，一个实用的充分检验是构造 $v>0$ 并验证 $-\mathcal L_0v>0$；这表明 $-\mathcal L_0$ 为非奇异 M 矩阵。严格数值认证必须对这个不等式采用有误差控制的计算，而不只是观察浮点结果的符号。

### 定理 6：任意有限个非负 Neumann 项都保持下界

记 $P_0=A\mathcal H$，$b=-\mathcal L_0^{-1}F(y)\ge0$。在定理 5 的条件下取

$$\delta_j=\sum_{k=0}^jP_0^k b.$$

则 $0\le\delta_j\le\delta_{j+1}\le\delta_{\rm Newton}$，而且

$$F(y)+F'(y)\delta_j=J'(y)P_0^j b\ge0.$$

因此即使内迭代提前停止，$y+\delta_j$ 仍是原问题的下界迭代点，且新残差非负。这给出了一个不会依靠范数相对误差来猜测正性的内求解策略。

**证明。** 非负 Neumann 级数的部分和递增且被全和控制。将 $\mathcal L_0P_0=-J'$ 代入，级数相邻项全部抵消，仅剩最后一项。再用非负二阶余项即可。证毕。

这个策略在 $\rho(C)\to1$ 时仍可能很慢；它解决的是正性保护，不自动解决临界加速。可与另一研究分支的谱约束/临界模态处理组合。

### 源 Newton 的一个完整条件收敛定理

令 $S=g\circ\Psi$ 在 $[0,w_*]$ 上二次连续可微，$w_*$ 是最小非负固定点。若 $S'\ge0$、$S(0)>0$，且对每个 $h>0$，沿区间的二阶余项严格为正，则从 0 开始的源 Newton 在每个非终止迭代点均满足 $\rho(S'(w_k))<1$，递增收敛到 $w_*$。

**证明要点。** 设 $r=S(w)-w>0$、$d=w_*-w>0$，严格序凸性给 $(I-S'(w))d>r>0$。于是 $S'(w)d<d$，由正向量的谱半径界得 $\rho(S'(w))<1$。Newton 增量 $\Delta=(I-S')^{-1}r$ 严格为正且严格小于 $d$；新的余项仍严格正。归纳得到有界递增序列。因 $\Delta\ge r$，增量趋零推出 $r\to0$，极限为固定点；最小性使其等于 $w_*$。证毕。

该定理是可用的充分条件体系，并不声称对每个混合 MAP，冻结分支存在性、严格序凸性和域条件均已自动验证。退化结构、可约性、零概率分量需要单独处理。

这些条件与原模型结构的连接是具体的：当冻结逆非负时，$\Psi'=A\ge0$，并且沿非负源方向
$\Psi''[h,h]=-\mathcal L_0^{-1}A_0''[\Psi'h,\Psi'h]\ge0$。再用 $g'\ge0$ 和 $g''\ge0$，可推出 $S'\ge0,S''[h,h]\ge0$。一般只能直接得到非严格不等式；严格性及冻结分支全域存在仍是需要处理的实质假设。

## 5. 已执行的多分布、低秩与反例实验

### 5.1 120 个随机模型

`run_frontier.py` 使用固定种子 202612100–202612219，状态数 $3,6,9,12$，每例含 1–3 种指数、Erlang、定长或星形 PH 跳幅，杀死率 $10^{-1}$ 到 $10^{-5}$，同时含 Brownian、正流体、负流体三类状态。所有分布族的跳跃强度采用非负因子；各族可以有不同的来源和目的状态结构。

| 指标 | 本次结果 |
|---|---:|
| 从一次 ADDA 初值开始、完整步 Newton 收敛 | 120/120 |
| Newton 更新次数 | 4–11 |
| 最大独立原方程残差 | $9.74\times10^{-13}$ |
| 最大小核心谱半径 | 0.983154 |
| 全部方向分量的最小值 | $8.33\times10^{-15}$ |
| 迭代原残差的最小分量 | $-7.91\times10^{-15}$，舍入量级 |
| 16 个独立参考比较的最大差 | $2.95\times10^{-12}$ |

PH 参考采用逐边多 PH 流体嵌入，非 PH 小例采用完整稠密 Jacobian Newton。数值无反例不构成 120 个模型之外的全局证明。

### 5.2 线性代数独立核对

三个 6 状态模型分别含 1、2、3 类分布；完整未知维数均为 24，小核心维数为 4、8、12。

- 低秩 Newton 方向与完整 Jacobian 直接求解的相对差不超过 $6.46\times10^{-16}$。
- 原线性方程的无穷范数残差不超过 $3.67\times10^{-15}$。
- 全残差导数与中心差分的相对差不超过 $1.36\times10^{-11}$。
- 矩阵函数导数与大块矩阵函数右上块的差不超过 $3.10\times10^{-15}$。
- 大反馈矩阵的非零谱与小核心谱的匹配误差不超过 $1.95\times10^{-16}$。
- 每个模型检验 1–8 项的正 Neumann 方向，均观察到方向非负、剩余到完整方向的差非负，以及线性残差非负。

### 5.3 不同分布仍可共享同一个反馈空间

专门构造一个 9 状态、$m=6$、指数/Erlang/定长三族均共享同一来源强度列的模型。逐族拼接得到 18 维反馈；合并共同左因子后只有 6 维，完整系统则为 54 维。5 次完整 Newton 更新后，独立原残差为 $2.34\times10^{-14}$，与完整稠密 Newton 的差 $3.61\times10^{-16}$。

### 5.4 真实计时与不利结果

每项 3 次实际运行，方法次序随机打乱，BLAS 单线程，统一原残差阈值 $10^{-12}$；这些计时包含一次 ADDA 初始化与线搜索检查。以下为中位数，单位秒。

| $s$ | 分布族 | 完整维数→核心维数 | 显式核心 Newton | 矩阵自由 GMRES | 稠密 Jacobian Newton |
|---:|---|---:|---:|---:|---:|
| 6 | 指数 | 24→4 | 0.00373 | 0.00523 | 0.00559 |
| 15 | 指数 | 150→10 | 0.00573 | 0.00693 | 0.02794 |
| 30 | 指数 | 600→20 | 0.01275 | 0.00854 | 0.17184 |
| 30 | 指数+Erlang | 600→40 | 0.02394 | 0.01239 | 0.26195 |
| 60 | 指数+Erlang | 2400→80 | 0.11719 | 0.02465 | 未运行 |

因此本分支的速度证据支持“可显著优于显式稠密 Jacobian，并在部分小模型胜过 GMRES”，不支持“必然优于强矩阵自由基线”。进一步优化应避免显式构造 $A$ 的全部列，或利用多个右端/低秩 Sylvester 求解；这里没有给未实现的优化编造速度数字。

## 6. 计算机辅助证明：从残差升级到真实误差界

### 6.1 证书定理

取有理中心 $c$、有理矩阵 $Y$、半径 $r>0$ 和闭球 $\mathcal B=\{x:\|x-c\|_\infty\le r\}$。用区间计算得到

$$\eta\ge\|YF(c)\|_\infty,\qquad
\theta\ge\sup_{x\in\mathcal B}\|I-YF'(x)\|_\infty.$$

若 $\theta<1$ 且 $\eta+\theta r<r$，并且 $F$ 在球上可微，那么球内存在唯一零点 $x_*$，且

$$\boxed{\|x_*-c\|_\infty\le\eta/(1-\theta).}$$

**证明。** $T(x)=x-YF(x)$ 在该球上 Lipschitz 常数不超过 $\theta$，且映入球内部，故 Banach 不动点定理给唯一不动点。由 $\|I-YF'(c)\|<1$，$YF'(c)$ 可逆，所以方阵 $Y$ 也可逆；不动点等价于 $F(x)=0$。最后比较 $T(x_*)$ 与 $T(c)$ 即得误差界。证毕。

这是经典验证数值方法的一个直接实例，不能将 Banach/区间 Newton/Krawczyk 原理本身称为本次新发明。新增工作是针对这套 MAP 原方程和临界约束推导、实现并实际通过证书。

### 6.2 为什么本次界限是严格的

`rational_certificate.py` 中所有区间四则运算都使用 Python `Fraction` 的任意长整数分数。候选中心和近似逆可以来自浮点算法，但进入验证器时已转换为确切有理数。指数跳跃下
$\phi(X)=(I-X)^{-1}$，三态模型只需 $2\times2$ 的有理区间矩阵逆；程序检查分母区间不含零。没有把浮点条件数估计、有限差分误差或 80 位近似当作严格证明。

证书还显式检查整个球处于概率可行域。严格性是对这里明确写出的模型数据、方程和有理区间实现而言；代码仍可由第三方复核，未经过形式化证明器认证。

### 6.3 临界三态的严格结果

模型为 $Q_{ii}=-1,Q_{ij}=1/2$，$\mu=(2,2,-1)$，$\sigma^2=(1,0,0)$，各态强度 1 的 Exp(1) 跳跃，$q=0$。平均漂移为零。参数化

$$X=\begin{bmatrix}-a&a\\b&-b\end{bmatrix},\qquad U=[u,1-u].$$

候选中心由独立的 `scipy.optimize.root` 加一次修正得到：

$$a=0.3772530819106576,\quad
b=0.5247973857434737,\quad
u=0.5473667657468261.$$

只保留原残差第一列的三个方程，并将原始精确导数限制到参数方向。验证结果为

$$r=10^{-16},\qquad \theta\le1.401\times10^{-15},\qquad
\|x_*-c\|_\infty\le5.24\times10^{-17}.$$

这里 $c$ 是上面十进制字符串的精确有理值。再严格计入它与实际 binary64 存储值的差，得到

$$\boxed{\|x_*-\widehat x_{\rm binary64}\|_\infty\le7.58\times10^{-17}.}$$

该参数范数同时控制 $X,U$ 的最大元素误差；若使用矩阵“最大绝对行和”范数，需要再乘至多 2。因为约束上恒有 $F\mathbf1=0$，三个受限方程为零也保证完整原方程为零。这是概率分支上的一个严格局部存在唯一性结果；概率目标的识别还使用原论文关于保守、非负漂移情形的解刻画。

### 6.4 正杀死率时的证书

同一模型使用全部六个未知量，不施加守恒约束。

| $q$ | 浮点原残差 | 证书球半径 | 有理中心的严格最大元素误差上界，向上取整 |
|---:|---:|---:|---:|
| $10^{-1}$ | $1.67\times10^{-16}$ | $10^{-16}$ | $4.71\times10^{-17}$ |
| $10^{-3}$ | $3.34\times10^{-16}$ | $10^{-14}$ | $1.10\times10^{-15}$ |
| $10^{-6}$ | $1.89\times10^{-15}$ | $10^{-12}$ | $3.29\times10^{-13}$ |
| $10^{-12}$ | $2.23\times10^{-16}$ | $10^{-10}$ | $7.36\times10^{-11}$ |

最后一行的界是上界，并不能单独证明实际误差达到该数量级；它严格显示这次验证能够证明的精度。实际 binary64 中心的误差界另存于 JSON 的 `binary_center_forward_bound_rational`，避免混淆十进制中心与二进制表示。

## 7. 猜想清单与筛选结果

| 编号 | 明确命题 | 结论与依据 |
|---|---|---|
| F01 | 共同列因子宽度为 $r$ 时，跳跃 Jacobian 秩至多 $rm$ | **已证明**，定理 1；三组独立线性核验 |
| F02 | 多种不同跳幅分布也可共享同一反馈空间 | **已证明且实现**，三族 54→6 维测试 |
| F03 | 原非线性问题能精确降为 $rm$ 个源变量 | **已证明，须固定冻结解分支**；16 个新模型验证 |
| F04 | 原外迭代全部非零局部慢谱都包含在小核心中 | **已证明**，定理 3；谱匹配至 $2\times10^{-16}$ |
| F05 | 精确、无重启预条件 GMRES 至多 $rm+1$ 步终止 | **已证明**；浮点/重启需要另加条件 |
| F06 | 非负低秩因子和小核心 $\rho<1$ 可给 Newton 正性保证 | **带明确冻结逆条件的定理**，定理 5 |
| F07 | 任意有限个正 Neumann 项都保持下界及非负线性残差 | **已证明**，定理 6；3×8 次方向试验 |
| F08 | 只要 Krylov 范数相对误差很小，方向就保持正性 | **已推翻**：$(1,10^{-16})$ 近似为 $(1,-10^{-12})$，相对误差约 $10^{-12}$ 但破坏非负性 |
| F09 | 任意概率可行初值都可直接采用完整 Newton 步 | **已推翻**：标量 $\mu=1,\lambda=2,q=.1,x=0$ 给 $F=-.1,F'=1$，下一步 $x=.1>0$ 不再是次生成元 |
| F10 | 只要线性核心维数更小，总耗时就一定更短 | **已推翻**：60 状态双族显式核心约比矩阵自由 GMRES 慢 4.75 倍 |
| F11 | 任意带符号的秩分解或源坐标变化仍保留核心非负性 | **已推翻**：相同模型经源基变换后核心出现约 $-74$ 的元素，原反馈算子未改变 |
| F12 | $10^{-16}$ 级残差蕴含 $10^{-16}$ 级前向误差 | **已推翻**：附件临界标量取 $x=-10^{-8}$，误差 $10^{-8}$ 而 $F=x^2(1/2+1/(1-x))\approx1.5\times10^{-16}$ |
| F13 | 临界三态约束解可以获得真正机器精度前向证书 | **计算机辅助证明成立**：binary64 中心误差 $\le7.58\times10^{-17}$ |
| F14 | 小型有理 MAP 可以只用精确分数区间完成零点认证 | **已实现并通过 5 个证书**，含临界与 $q=10^{-12}$ |
| F15 | 跳幅的随机大小次序使矩阵 $\phi(X)$ 逐元素同序 | **已推翻**：$X=[[-1,1],[0,0]]$，$e^{2X}-e^X$ 的对角元素为负、右上元素为正 |
| F16 | 从原算法下界初值出发，所有非退化有杀死混合 MAP 的完整 Newton 都无需回溯 | **数值支持、一般定理未完成**：本次 120/120 成功；不能据此删除条件 |
| F17 | 用前两个跳幅矩即可精确决定首次通过矩阵 | **已推翻**：Exp(1) 与 $P(J=1/4)=16/25,P(J=7/3)=9/25$ 都有一阶矩 1、二阶矩 2，但在 $X=-1$ 时 Laplace 值不同 |
| F18 | 低秩方法只适用于 PH 跳跃 | **已推翻**：定长族用 $e^{aX}$ 及精确 Fréchet 导数直接实现 |
| F19 | 固定正数目的 Neumann 内迭代同时保证全局正性与局部二次收敛 | **前半有条件成立，后半一般不成立**：固定截断保留非零线性误差传播，通常只有线性；需内精度随残差收紧 |
| F20 | 可用同一个低秩框架同时解释非线性维数、Newton 线性代数和外迭代慢谱 | **已建立精确代数体系**，定理 1–4；大规模最快实现仍待研究 |
| F21 | 精确源空间与 Perron 谱约束可把未知数进一步减为 $r(m-1)$ | **已证明局部等价，尚未通用实现**，定理 4B；需要受限冻结 Jacobian 可逆与选定分支 |

F19 的“通常线性”可以直接从固定截断看出：预条件 Jacobian 为 $I-P_0$，以 $\sum_{j=0}^kP_0^j$ 作固定近似逆时，解附近误差的一阶传播为 $P_0^{k+1}$。只要该矩阵不为零，就没有一般二次收敛。

## 8. 新颖性边界和下一步真正值得推进的问题

Newton、Woodbury/Schur 补、M 矩阵、低秩 Markov 链算法和区间验证均已有广泛文献。本次可合理定位为：把这些工具针对论文中的混合 MAP 积分方程统一成**共同反馈空间的精确源变量体系**，并形成真正的误差证书；是否达到可发表的新颖性，仍需更系统的文献比较。

最值得继续研究的三点是：

1. 在易核验的原始 MAP 假设下，证明冻结分支全域存在和正性，从而把源 Newton 的条件定理提升为概率模型层面的全局定理。
2. 将精确源空间与 Perron/临界约束结合，在核心上定位并去掉接近 1 的慢模态，同时保留正性和目标分支。
3. 把小维有理区间认证扩展到中等规模矩阵：用有界舍入的 Sylvester/低秩逆作用验证 $I-YF'(\mathcal B)$，避免形成完整区间 Jacobian。本次并未实现这一扩展。

## 9. 文献定位

以下只使用原始论文、作者稿或官方学术发布页；不把这些文献的一般理论作为本次首创。

1. Liu, Xue, Zhang (2025), *Computation of First Passage of Markov Additive Processes*, 用户上传论文，DOI: https://doi.org/10.1007/s10915-025-02892-3 。本分支沿用其原积分方程与冻结 LQME 的 ADDA。
2. Bini, Latouche, Meini (2022), *Numerical Solution of a Matrix Integral Equation Arising in Markov-Modulated Lévy Processes*. DOI: https://doi.org/10.1137/21M1436543 ；作者稿：https://people.dm.unipi.it/bini/mmlp_rev.pdf 。已有积分矩阵方程及固定点/Riccati 研究背景。
3. Guo (2001), *Nonsymmetric Algebraic Riccati Equations and Wiener–Hopf Factorization for M-Matrices*. DOI: https://doi.org/10.1137/S0895479800375680 。已有 M 矩阵相关 Newton 与概率解框架。
4. Bini, Favati, Meini, *A Compressed Cyclic Reduction for QBD Processes with Low-Rank Upper and Lower Transitions*. DOI: https://doi.org/10.1145/2185395.2185424 ；作者会议摘要：https://www.igpm.rwth-aachen.de/Download/reports/Tensorworkshop2011/Meini.pdf 。说明低秩跳转降维思想并非新出现。
5. Seo, Kim (2014), *Convergence of Pure and Relaxed Newton Methods for Solving a Matrix Polynomial Equation Arising in Stochastic Models*. DOI: https://doi.org/10.1016/j.laa.2013.10.043 。已有最小非负矩阵解的单调 Newton 理论。
6. Rump (2010), *Verification Methods: Rigorous Results Using Floating-Point Arithmetic*, Acta Numerica 19, 287–449. DOI: https://doi.org/10.1017/S096249291000005X ；作者稿：https://www.tuhh.de/ti3/rump/intlab/ActaNumerica2010.pdf 。验证零点和误差界的经典基础。

## 10. 复现

在交付包根目录执行：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python research/frontier/run_frontier.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python research/frontier/run_source.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python research/frontier/rational_certificate.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python research/frontier/verify_certificates.py
```

只运行临界证书可加 `--critical-only`。依赖为 NumPy、SciPy、threadpoolctl；有理区间部分仅使用 Python 标准库的 `fractions`。程序只向自身研究目录写结果，仅读取本项目 `experiments/` 中的既有实现。不同机器及同时运行的其他任务会改变时间，数学残差、证书严格不等式和代数恒等式应首先复核。
