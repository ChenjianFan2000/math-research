"""Assemble the Chinese research report from the actual measured results."""
from pathlib import Path
import json
import csv
import hashlib

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'output'


def load(name):
    return json.loads((OUT/'results'/f'{name}.json').read_text())


def mdtable(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |',
                      '| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])


def normalize_metadata():
    # This corrects documentation fields only. No timing, iteration history,
    # residual, or solution is changed after the measurement.
    for name in ['paper','nearcritical']:
        path=OUT/'results'/f'{name}.json'
        d=json.loads(path.read_text())
        d['environment']['stopping']='Algorithm2 and Newton: physical infinity residual <= 1e-12. Fluid and inner ADDA: step <= 4e-15*(1+norm), followed by an independent physical-residual check.'
        d['environment']['note']='Reimplemented algorithms, not author code. Single BLAS thread. Timed Newton includes two ADDA warm starts. Reference error is cross-algorithm agreement, not a rigorous forward-error bound.'
        d['environment']['metadata_correction']='Newton adda_steps was a zero placeholder and is now null (not recorded). warm_steps is recovered from the original solver configuration. Numerical observations are unchanged.'
        for r in d['rows']:
            if r['method'].startswith('newton'):
                r['adda_steps']=None
                r['warm_steps']=2
                r['warm_adda_steps']=None
            else:
                r['warm_steps']=0
                r['warm_adda_steps']=None
        path.write_text(json.dumps(d,indent=2))
        with (OUT/'results'/f'{name}.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(d['rows'][0]));w.writeheader();w.writerows(d['rows'])


def main():
    normalize_metadata()
    paper=load('paper')
    tab=[]
    for s in [15,30,45,60,75]:
        d={r['method']:r for r in paper['rows'] if r['s']==s}
        keys=['algorithm2_syl','algorithm2_cached_schur','algorithm2_shared_phi','fluid_embedding','newton_preconditioned']
        times=[d[k]['seconds_median'] for k in keys]
        tab.append([s,*[f'{t:.6f}' for t in times],f'{times[2]/times[4]:.2f}×',
                    f"{d[keys[2]]['outer_steps']} / 2+{d[keys[4]]['newton_steps']}"])
    performance=mdtable(['s','Alg2逐行Sylvester/s','Alg2缓存Schur/s','Alg2精确共享核/s','流体嵌入/s','结构Newton/s','对共享核加速','基线LQME数 / 热启动+Newton数'],tab)
    tab=[]
    near=load('nearcritical')
    for q in [.01,.001,.0001,.000001]:
        d={r['method']:r for r in near['rows'] if r['q']==q}
        a,f,n=[d[k] for k in ['algorithm2_shared_phi','fluid_embedding','newton_preconditioned']]
        tab.append([f'{q:g}',a['outer_steps'],n['newton_steps'],
                    f"{a['seconds_median']:.6f}",f"{f['seconds_median']:.6f}",f"{n['seconds_median']:.6f}"])
    near_table=mdtable(['q','Alg2 LQME数','Newton更新数','Alg2共享核/s','流体嵌入/s','Newton/s'],tab)
    non=load('nonph');tab=[]
    for s in [9,15,30]:
        d={r['method']:r for r in non['rows'] if r['s']==s}
        a,n=d['algorithm2_shared_phi'],d['newton_preconditioned']
        tab.append([s,a['outer_steps'],n['newton_steps'],f"{a['seconds_median']:.6f}",
                    f"{n['seconds_median']:.6f}",f"{a['seconds_median']/n['seconds_median']:.2f}×",
                    f"{n['residual_independent']:.2e}"])
    non_table=mdtable(['s','Alg2 LQME数','Newton更新数','Alg2/s','Newton/s','加速','Newton原残差'],tab)
    critical=json.loads((ROOT/'analysis/critical_fluid_comparison.json').read_text())
    tab=[]
    for r in critical['comparisons']:
        f=r['fluid'];c=r['continuation'];fv=f['verification'];cv=c['verification']
        tab.append([r['s'],f['info']['steps'],f"{fv['independent_sylvester_residual']:.2e}",
                    f"{fv['u_rowsum_error']:.2e}",c['constrained_info']['newton_steps'],
                    f"{cv['independent_sylvester_residual']:.2e}",
                    f"{max(cv['x_rowsum_error'],cv['u_rowsum_error']):.2e}"])
    critical_table=mdtable(['s','流体ADDA次数','流体残差','流体命中概率行和误差','约束修正次数','约束解残差','约束行和误差上限'],tab)
    comparisons=sum(len(load(n)['rows']) for n in ['paper','nearcritical','nonph','random','ablation'])
    timed_runs=sum(r['repeats'] for n in ['paper','nearcritical','nonph','random','ablation'] for r in load(n)['rows'])

    text=r'''# Markov 加性过程首次通过算法：数学改进与真实数值验证

**审阅论文**：Changli Liu, Jungong Xue, Junxin Zhang, *Computation of First Passage of Markov Additive Processes*, Journal of Scientific Computing 103:81 (2025), DOI [10.1007/s10915-025-02892-3](https://doi.org/10.1007/s10915-025-02892-3)。

**研究日期**：2026-12-04。代码由论文公式重新实现；不是作者代码。全部表格来自本次实际执行，计时保留原始重复样本。证明与实验结论分开陈述。

## 1. 已经得到的改进

本次工作支持三项实质性改进。

1. **共享相型跳跃的精确消元**：将重复的相型 Sylvester 方程化成一次共享有理矩阵函数，避免显式引入全部辅助未知量。没有拟合跳跃分布，也没有改变概率模型。
2. **带 Sylvester 预条件的精确导数 Newton–Krylov**：对原积分方程求 Newton 修正，保留混合 Brownian、上流体、下流体状态的结构，不构造完整稠密 Jacobian。在论文例3的75状态版本中，较已使用相同精确共享核的 Algorithm 2 加速 **6.78倍**，较本环境重实现的流体嵌入加速 **22.0倍**。
3. **临界漂移下的守恒约束消元**：当 $q=0,\kappa\ge0$ 时，把 $X1=0,U1=1$ 写入未知量参数化，消去导致虚假概率亏损的自由度。临界60状态测试中，流体嵌入残差约 $5.0\times10^{-15}$，但命中概率行和误差约 $8.57\times10^{-7}$；约束修正同时把残差和守恒误差降到约 $10^{-15}$。

此外，算法1的零移位边界与式(6.4)的归一化/维度缺漏有可复现修正。上述结果并不等于 Newton、Schur 补或临界去奇异技术在文献中首次出现；它们构成相对本文算法的具体推导、实现与验证。

## 2. 验证设计及可复现范围

本次完成 **@COMPARISONS@ 个算法—模型对照、@RUNS@ 次重复计时运行**，另有临界、边界及导数验证。主实验包括原文例1/2/3的多个规模、保守生成矩阵的近临界模型、非PH定长跳跃、5个固定种子的随机混合模型。程序支持所有跳跃共享一个分布的星形PH、Exp(1)、定长1三类；多分布族的公式已推导，但没有把“每条边任意不同分布”宣称为已实现范围。

环境为 Python 3.12.16、NumPy 2.3.5、SciPy 1.17.0、float64、Linux x86_64；BLAS/OMP均为单线程。例3每种方法5次，其他主实验3次，方法顺序固定种子随机打乱，报告墙钟时间中位数。完整环境与每次计时在 `output/results/*.json`。

公平性措施如下：

- 重新实现原文 Algorithm 1（ADDA，$\eta_1=1.1,\eta_2=0.9$）、Algorithm 2 和第6节流体嵌入；不拿不同机器上的原文 MATLAB 秒数计算倍率。
- 除逐行 Sylvester 版本外，还增加缓存 Schur 分解的强基线，以及已经使用同一精确共享核的 Algorithm 2。这样可以区分减少重复计算与改变外层算法带来的收益。
- Algorithm 2 与 Newton 主比较采用同一原方程物理残差阈值 $\|F(U,X)\|_\infty\le10^{-12}$；这有意不同于原文仅用相邻差的停止规则。流体嵌入及所有内层ADDA用 $4\times10^{-15}(1+\|\Phi\|_\infty)$ 的步长阈值停止，再独立检查原方程残差。
- Newton时间包含两次ADDA热启动、预条件器建立、GMRES和回溯；“Newton更新数”不包含这两次热启动。原表中的LQME数含第一次初始化求解。
- PH结果用独立逐行 Sylvester 公式复核残差，另检查 $U\ge0$、$U1\le1$、$X$ 非对角非负、$X1\le0$、谱实部不正。没有对最终输出做裁剪以掩盖误差。
- `reference_error` 是两种算法的一致性差，不能当作已知真值的前向误差。真正已知前向误差来自标量精确解和三态80位参考解。临界大矩阵还使用守恒偏差给出前向误差下界。

82个主对照全部通过独立残差与结构核验，最大原方程残差为 $9.98\times10^{-13}$。最大算法间差 $1.32\times10^{-9}$ 出现在 $q=10^{-6}$ 的近临界模型，再次说明小残差不等于小前向误差。

### 原文算例的一个重要约定

视觉核对PDF第23、25页后，例1/例3印出的三对角 $Q$ 首末对角都是 $-2$，只有一个相邻 $+1$，所以两个端点行和为 $-1$。它是带端点额外杀死率1的次生成矩阵。主例3按**印刷参数**计算，并明确称为printed模型；近临界及非PH补充实验把首末对角改为 $-1$，另标为conservative模型。没有静默改模型后声称逐字复现。

## 3. 数学改进一：精确消去共享PH辅助未知量

令 $m=s_b+s_u$、$P(U)=[I_m;U]$。如果非负跳跃测度可分成少数共享分布族

$$A(dz)=\sum_r B_r\,dF_r(z),\quad z>0,$$

则原积分项精确等于

$$\mathcal J(U,X)=\sum_r B_rP(U)\phi_r(X),\qquad
\phi_r(X)=\int_0^\infty e^{zX}\,dF_r(z).$$

这使相同分布只计算一次矩阵函数。它是方程层面的消元，不是把不同目的状态的Markov相位直接合并。

### 3.1 论文例3的显式有理公式

论文星形PH参数记为

$$a_i=r_1^{-i},\quad b_i=(r_2/r_1)^i,\quad
h=\frac{1+\sum_i a_i/b_i}{c},\quad
p_i=ha_i,\quad q_i=hb_i,\quad d=hc.$$

设 $R_i=(q_iI-X)^{-1}$。将相位 Sylvester 方程的叶节点逐个消去，可得

$$\boxed{\phi(X)=d\,A(X)^{-1}},\qquad
\boxed{A(X)=dI-X\left(I+\sum_i p_iR_i\right)}.$$

证明只需把叶相位关系 $W_i(q_iI-X)=q_iW_0$ 代入中心相位方程。等价形式为

$$A(X)=(d+\sum_i p_i)I-X-\sum_i p_iq_iR_i.$$

若 $X$ 为次生成矩阵，则 $R_i\ge0$、$R_i1\le q_i^{-1}1$，因此 $A$ 为Z矩阵且 $A1\ge d1>0$，是非奇异M矩阵。于是

$$\phi(X)\ge0,\qquad\phi(X)1\le1,$$

并且 $X1=0$ 时 $\phi(X)1=1$。这是精确结构性质，没有近似误差。

一次函数计算只需 $\ell-1$ 个移位系统和一个最终系统，尺寸都是 $m\times m$。代码通过线性方程求解实现逆的作用。缓存所有 $R_i$ 的存储量为 $O(\ell m^2)$。

### 3.2 精确导数

对任意方向 $E$，

$$\boxed{L_\phi(X,E)=\frac1d\phi(X)
\left[E+\sum_i p_iq_iR_iER_i\right]\phi(X)}.$$

因此每个Newton点只构造一次缓存，所有GMRES矩阵向量乘都不必重新分解矩阵。正和结构还给出 $E\ge0\Rightarrow L_\phi(X,E)\ge0$。

独立验证：与原始PH Sylvester方程的函数差不超过 $2.1\times10^{-15}$；导数通过大块矩阵函数的右上块独立核对，相对差不超过 $6.4\times10^{-15}$；直接在 $[0,\infty)$ 对矩阵指数积分，与精确公式相差 $4.5\times10^{-15}$。数据见 `kernel_validation.json`。

仅这一改进不会改变 Algorithm 2 的收敛阶。对于很小矩阵，它也可能比缓存Schur稍慢；例3的15状态测量就是如此。

## 4. 数学改进二：原积分方程的结构Newton

记

$$D=\operatorname{diag}(\sigma_i^2/2),\quad
R=\operatorname{diag}(\mu_i'),\quad
C=\bar Q-\Delta_\nu-qI_s.$$

原方程写为

$$F(U,X)=\underbrace{DPX^2-RPX+CP}_{\mathcal A(U,X)}+\mathcal J(U,X)=0.$$

论文 Algorithm 2 正是

$$\mathcal A(y_{k+1})+\mathcal J(y_k)=0,\quad y=(U,X).$$

它每步精确解决非跳跃部分，但冻结了整个跳跃反馈。

### 4.1 完整Fréchet导数

设方向为 $(V,E)$，$Z=[0;V]$。由于扩散只在Brownian状态、$DZ=0$，

$$\begin{aligned}
F'[V,E]={}&DP(XE+EX)-R(ZX+PE)+CZ\\
&+\sum_r B_r\{Z\phi_r(X)+P L_{\phi_r}(X,E)\}.
\end{aligned}$$

每步用GMRES求解 $F'[\Delta U,\Delta X]=-F$。这是真正的原方程Newton修正，且导数不是有限差分。整套残差导数的独立中心差分核验，在PH、指数和定长三类上相对差约 $1.5$–$2.1\times10^{-11}$。

### 4.2 为什么采用一个Sylvester预条件器

对方程使用论文的 $H^{-1}$ 行缩放，令

$$M_0=H^{-1}(\Delta_\nu+qI-\bar Q),\qquad
Y=\begin{bmatrix}X_b\\U\end{bmatrix},$$

$$D_0=\begin{bmatrix}I_{s_b}&0\\0&-M_{0,ud}\end{bmatrix},\qquad
A_1=\begin{bmatrix}E_b&M_{0,bd}\\0&M_{0,dd}\end{bmatrix}.$$

为了求冻结积分导数 $L_0=\mathcal A'$ 的逆，设右端为 $G$，先由上流体行得到

$$\Delta X_u=-M_{0,ud}\Delta U-G_u.$$

令 $E_c=[0;-G_u]$、$T=[\Delta X_b;\Delta U]$，则其余行恰好化为

$$\boxed{(A_1-YD_0)T+T(-X)=YE_c-G_{bd}}.$$

解一个 $n\times m$ Sylvester方程后，恢复 $\Delta X=D_0T+E_c$、$\Delta U=T_d$。每个Newton点缓存两侧Schur分解，预处理成本 $O(n^3+m^3)$，每次应用成本 $O(n^2m+nm^2)$。不必形成 $(sm)\times(sm)$ Jacobian。

例如 $s=75,m=50$ 时，完整Jacobian有3750阶、约1406万个元素；本预条件器的Sylvester系数只有50阶。原流体嵌入引入750个相位后有825个状态，ADDA初始化块有850阶。这里说的是矩阵维数及存储复杂度，没有声称测量过峰值内存。

### 4.3 与原迭代的精确关系

若原外层映射为 $T$，在解处由隐函数定理得

$$T'(y_*)=-L_0^{-1}\mathcal J'(y_*),$$

所以

$$\boxed{L_0^{-1}F'(y_*)=I-T'(y_*)}.$$

原方法把慢模态逐次乘以 $T'$，Newton则直接解包含 $I-T'$ 的修正方程。这解释了收益来自哪里，也解释了临界时为什么单靠预条件器仍不足够：若 $T'$ 有特征值1，完整Newton导数仍然奇异。

### 4.4 能证明到什么程度

若 $F$ 在目标附近二阶连续可微、$F'(y_*)$ 可逆，足够接近时精确Newton局部二次。不精确线性解满足强迫项 $\eta_k=O(\|F_k\|)$ 时保留相应局部阶。本实现采用随残差减小的强迫项与有限精度下限，不宣称无限精度下的无条件渐近结论。

严格Hurwitz的目标下，有限跳跃测度可由指数衰减控制导数，给出解析邻域；含零特征值时PH仍解析，一般重尾分布需要额外条件。Armijo回溯、可行域检查和原迭代回退提供工程保护，但不构成任意初值全局收敛证明。

进一步，在分量非负方向上可证明 $F''[h,h]\ge0$。若每步还满足 $-F'(y_k)^{-1}\ge0$，从原算法的下界初值出发，精确Newton保持 $y_k\le y_{k+1}\le y_*$。充分条件及证明在 `analysis/math_audit.md`；主程序没有逐步验证这些谱条件，因此没有把这一条件定理误写成实际实现的全局保证。

## 5. 主数值结果：例3

参数按原文：$s_b=s_u=s_d$，Brownian方差1，漂移为上两类1、下类−1，$\lambda=0.1,q=0.01,\ell=10,r_1=2,r_2=1,c=1.5$。下表均为5次中位数。

@PERFORMANCE@

在75状态上，结构Newton的独立残差为 $1.79\times10^{-15}$，与独立流体嵌入解的无穷范数差为 $1.99\times10^{-15}$。累计2次热启动后只用4次Newton更新；基线需要73次LQME求解。相对逐行Sylvester版本约79.9倍的数字包含大量重复分解开销，因此最主要的对比应是**相同共享核下的6.78倍**。

75状态的一次Newton残差轨迹为

$$1.449\times10^{-2}\to1.353\times10^{-3}
\to7.398\times10^{-6}\to2.048\times10^{-10}\to6.51\times10^{-16}.$$

这些点支持局部快速收敛；不是只根据“迭代次数减少”推断二次阶。

![例3实测速度及残差](figures/performance.png)

### 5.1 近临界保守模型

将端点改为保守生成矩阵，固定 $s=15,\lambda=1/3$，底层平均漂移为零，用正 $q$ 接近临界。每种方法3次中位数。

@NEAR@

$q=10^{-6}$时，Newton相对共享核外迭代约快261倍，但流体嵌入仍快于Newton。因此不能声称新方法在所有PH规模上优于流体嵌入。

### 5.2 非PH定长跳跃

把跳幅设为恒定1，则 $\phi(X)=e^X$，这是非退化有限PH分布不能精确表示的情形。使用矩阵指数的精确Fréchet导数，同一Newton框架仍有效。参数为保守 $Q,q=0.01,\lambda=0.3$，3次中位数。

@NONPH@

30状态时，Newton与独立收敛的Algorithm2输出差约 $2.24\times10^{-11}$。这里是算法一致性验证，没有相型嵌入参考，也没有把该差当成已知真值误差。

### 5.3 随机混合模型及负面结果

5个固定种子的9状态随机模型允许Brownian漂移为正或负、上下流体速度不同、状态切换跳跃与独立Poisson跳跃同时存在。Newton均4–5步收敛，独立残差约 $6.1\times10^{-16}$ 至 $2.0\times10^{-15}$，与正确缩放的流体嵌入一致。

但原文例1/2的跳跃是单指数，嵌入新增状态很少。例2的60状态，流体嵌入仅0.00564秒，共享核Algorithm2约0.0905秒；本次带预条件的不精确Newton因边界可行性回溯只接受很小步长，反而需42步、0.2586秒。不带预条件的Newton是5步、0.0404秒。此失败模式保留在 `ablation.json`。它揭示了低精度Krylov方向和接近零的概率分量之间的冲突，支持保留流体嵌入并按结构选择方法，而不是统一替换。

## 6. 数学改进三：临界时精确消去概率亏损自由度

### 6.1 一个可严格推导的慢收敛反例

取单一Brownian状态，$\sigma^2=\mu'=\lambda=\beta=1$，跳幅Exp(1)，$q=0$。平均漂移 $\kappa=0$，正确目标 $x_*=0$。

原残差可无消减地写为

$$F(x)=\tfrac12x^2-x-1+\frac1{1-x}
=x^2\left(\tfrac12+\frac1{1-x}\right).$$

把原算法内层方程精确解为标量负根，外层仍满足

$$x_{k+1}=x_k+\tfrac32x_k^2+O(x_k^3),\quad
|x_k|\sim\frac2{3k},\quad
|x_{k+1}-x_k|\sim\frac2{3k^2}.$$

所以这个合法临界例的外层是 $1/k$ 次线性收敛，不能把论文测试中的线性行为当成通用结论。按原文 $\Delta_k\le10^{-12}$ 的停止规则真实运行，得到：

| 指标 | 实际结果 |
| --- | ---: |
| 外层标量更新次数 | 816,498 |
| 相邻差 | $9.9999895225\times10^{-13}$ |
| 原方程残差 | $9.9999731929\times10^{-13}$ |
| **相对精确解0的真实误差** | **$8.1649570875\times10^{-7}$** |

这里采用与Algorithm2数学相同的闭式内层求解，排除了内层求解不准造成的干扰。完整Newton也只有误差比约1/2，因为 $F'(0)=0$、目标是二重根。

### 6.2 把已知守恒条件放进未知量

保守 $Q$、$q=0,\kappa\ge0$ 时，论文的概率刻画已经告诉我们

$$X1=0,\qquad U1=1.$$

据此每行消去最后一列：

$$X_{i,m}=-\sum_{j<m}X_{ij},\qquad
U_{i,m}=1-\sum_{j<m}U_{ij}.$$

在这个流形上 $F1=0$，所以只保留残差前 $m-1$ 列。未知量与方程数同时从 $sm$ 降到 $s(m-1)$。若受限Jacobian可逆，则约束Newton局部二次；无需要求原完整Jacobian可逆。

这不是把已经算错的输出事后归一化。最终仍在这个流形上求解**原方程**，并用完整残差检查。

冻结导数也保持零行和切空间。将约束右端 $\widehat G$ 补成 $[\widehat G,-\widehat G1]$，用同一个Sylvester逆，再舍去方向最后一列，即为受限预条件器。不能给右端补零列。

### 6.3 三态混合模型：80位参考解验证

取 $s_b=s_u=s_d=1$，$Q$ 非对角为1/2、对角为−1，漂移 $(2,2,-1)$，方差 $(1,0,0)$，各态强度1的Exp(1)跳跃。此时 $\kappa=0$，并非纯Brownian特殊情形。

用 $X=[[-a,a],[b,-b]],U=[u,1-u]$ 参数化。80位 `mpmath` 独立解给出

$$a=0.37725308191065760835\ldots,\quad
b=0.52479738574347366092\ldots,\quad
u=0.54736676574682604764\ldots.$$

从 $(a,b,u)=(0.2,0.8,0.4)$ 出发，4次约束Newton更新的约束残差轨迹为

$$0.7\to1.338\times10^{-2}\to1.086\times10^{-5}
\to1.195\times10^{-11}\to1.943\times10^{-16}.$$

相对80位参考的参数无穷范数误差为 $1.11\times10^{-16}$。完整6阶Jacobian最小奇异值约 $1.41\times10^{-16}$；受约束3阶Jacobian最小奇异值为1.04768。这提供了奇异方向被消除的直接证据。

![临界标量及混合模型验证](figures/critical_accuracy.png)

### 6.4 临界大矩阵：延续初始化与准确性

单纯“原算法2步后投影”的初值并不充分：$s=15,30,60$ 的直接约束Newton回溯失败；$q_0=0.01$的近解也未使30/60状态成功。将初始杀死率降到 $q_0=10^{-3}$，先解正则化问题，再投影并对**目标 $q=0$**做约束Newton，在 $s=9,15,30,60$ 全部成功。每次正杀死率种子求解用6步Newton，之后约束修正用4、4、5、6步。全部失败记录也保留。

将这些解与临界原流体嵌入对照：

@CRITICAL@

真实目标满足 $U_*1=1$，因此

$$\|\widehat U-U_*\|_\infty
\ge\|(\widehat U-U_*)1\|_\infty
=\|\widehat U1-1\|_\infty.$$

所以表中的流体行和偏差是**真实前向误差的下界**，不依赖把另一算法当作真值。60状态例已经证明原流体输出的误差至少为 $8.57\times10^{-7}$，尽管残差约 $5\times10^{-15}$。约束输出满足同样小的原方程残差及机器精度守恒条件；没有为其所有矩阵元素给出未经证明的 $10^{-15}$ 前向误差上界。

正杀死率延续是局部初始化保护，不是全局收敛保证。60状态约束修正第一步仍需要回溯到1/128，随后接受全步。不能将固定 $q_0=10^{-3}$ 宣称为对所有尺度模型通用的最优参数。

## 7. 可复现的实现修正

### 7.1 Algorithm 1的严格移位

论文要求

$$\Delta_i>\delta_i=\frac{-E_i+\sqrt{E_i^2+4M_{ii}}}{2},$$

但设置 $\Delta_i=1.1\delta_i$。当 $M_{ii}=0,E_i\ge0$ 时仍为0，不能满足严格条件。一态合法模型 $M=0,E=1$ 会导致 $\beta=0.9/0$。加入严格正移位后，4次ADDA得到精确 $\Lambda=0$。

还应稳定计算正漂移情形的根：

$$\delta_i=\frac{2M_{ii}}{\operatorname{hypot}(E_i,2\sqrt{M_{ii}})+E_i}\quad(E_i\ge0).$$

代码在乘法移位未能形成严格大于时加尺度相关正下限。主计时模型的 $\delta_i$ 均严格正，因此没有借此改动原文调参。这个修复解决定义域，不保证极小杀死率或临界特征值的高相对精度。

### 7.2 式(6.4)的一般漂移与杀死

第21页所写 $\widetilde Q_{EE}-qI_m$ 的块实际为 $s\times s$，应处理所有原状态的 $qI_s$。原下行态漂移可为任意负数，不能无行缩放地改成−1。正确构造保留原 $\mu_d'$，辅助相位速度取−1；杀死只作用于全部原状态，辅助相位不杀死；最后按扩展 $H$ 统一行缩放。

二态例 $Q=[[-1,1],[1,-1]],\mu'=(1,-2),q=0.1$ 的真解为 $U=0.4,X=-0.7$。正确实现原残差 $1.11\times10^{-16}$；直接把原下行漂移改成−1得到原残差0.294；遗漏下行态杀死得到原残差0.0426。它们能把改错后的方程解得很准，因此必须检查原方程。这里指出的是所印公式的缺漏，不能据此断言作者程序采用了同样错误。

## 8. 建议采用的算法路线

| 模型结构 | 有证据支持的选择 | 原因 |
| --- | --- | --- |
| 指数或低阶PH，嵌入规模小 | 原文流体嵌入+ADDA | 例1/2实测最有效；无需强行替换 |
| 多状态共享中高阶PH | 精确共享核+结构Newton | 消去辅助未知量并加速外层；例3证据最充分 |
| 非PH但矩阵函数及导数可算 | 结构Newton，保留原固定点作启动/回退 | 定长跳跃实测有效；一般数值积分还需误差控制 |
| $q=0,\kappa\ge0$，尤其临界 | 守恒降维+正杀死率延续初始化 | 去掉概率亏损方向；同时检查原残差与守恒 |
| 接近临界但 $q>0$ | 比较小规模流体嵌入与Newton的实际代价 | 本次小规模流体嵌入有时更快 |

最值得继续研究的理论问题是受约束Jacobian在更一般MAP上的非奇异性，以及能同时处理稀疏概率边界与不精确Krylov方向的全局策略。当前已经证明的消元、导数、预条件恒等式及临界反例不依赖这些尚未完成的推广。

## 9. 复现文件与运行方式

完整压缩包包含 `experiments/` 源码、`analysis/`独立证明与反例、`output/results/`原始CSV/JSON、数值解NPZ、图表与本报告。`Reproduce_MAP_Study.ipynb` 提供小型交互复现入口。

```bash
python3 -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 experiments/run_benchmarks.py --suite paper --repeats 5
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 experiments/run_benchmarks.py --suite nearcritical --repeats 3
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python3 experiments/critical_continuation.py --fluid-comparison \
  --output analysis/critical_fluid_comparison.json
python3 analysis/critical_scalar.py
OPENBLAS_NUM_THREADS=1 python3 analysis/critical_mixed.py
```

其他套件为 `--suite nonph`、`random`、`ablation`。`python3 experiments/validate_results.py`核验全部主实验，`python3 experiments/build_figures.py`从原始结果重建图表。不同硬件和BLAS会改变秒数；应首先核对数学残差、迭代轨迹、守恒及交叉算法一致性。

## 10. 文献定位

[1] Liu, Xue, Zhang (2025), 上传论文，尤其(3.3)–(3.9)、Algorithm 1/2、§6–7。

[2] Bini, Latouche, Meini (2022), *Numerical Solution of a Matrix Integral Equation Arising in Markov-Modulated Lévy Processes*, SIAM J. Sci. Comput. 44(4), A2669–A2690. [作者稿](https://people.dm.unipi.it/bini/mmlp_rev.pdf)，[DOI](https://doi.org/10.1137/21M1436543)。该文已有二次方程/非对称Riccati外迭代框架。

[3] Guo, Iannazzo, Meini (2007), *On the Doubling Algorithm for a (Shifted) Nonsymmetric Algebraic Riccati Equation*, SIAM J. Matrix Anal. Appl. [DOI](https://doi.org/10.1137/060660837)。临界Riccati移位加速已有明确先例。

[4] Iannazzo, Poloni (2013), *A Subspace Shift Technique for Nonsymmetric Algebraic Riccati Equations*, Numer. Linear Algebra Appl. 20(3), 440–452. [arXiv:1011.1363](https://arxiv.org/abs/1011.1363)。它研究接近临界的谱子空间处理。

因此本报告主张“针对本文、具备推导与实际验证的改进”，不以有限检索声称全球首次或已达到完整发表级新颖性证明。
'''
    for a,b in {'@COMPARISONS@':str(comparisons),'@RUNS@':str(timed_runs),
                '@PERFORMANCE@':performance,'@NEAR@':near_table,'@NONPH@':non_table,
                '@CRITICAL@':critical_table}.items():
        text=text.replace(a,b)
    path=OUT/'MAP_Algorithm_Improvements_ZH.md'
    path.write_text(text,encoding='utf-8')
    print(path, 'characters',len(text),'timed_runs',timed_runs)


if __name__ == '__main__':
    main()
