# MAP 首次通过算法的进一步研究
## 原论文审计、40 项命题筛选、谱约束正则化与低秩非线性消元

**研究日期：2026-12-04。** 依据用户上传的原论文、改进说明、可复现代码及 CSV，本次重新推导、独立审计并实际运行新实验。原研究未修改原附件与独立保存的 `baseline/`；集成到仓库后直接复用本项目的 `experiments/`、`analysis/`、`output/`。本文中的“已证”指给出了明确假设下的数学工作证明；“严格证书”指使用精确有理区间完成计算机辅助验证；数值一致性和随机实验不被当作一般性证明。新颖性评价是有边界的文献对照，不是全球优先权认定。

## 研究结论

**已有改进基本正确且有实质价值；进一步的重点可以从“加快原迭代”推进到“改变问题的坐标和有效维数”。** 本次完成的最强结果是：

1. 将附件仅在 `q=0, κ≥0` 使用的守恒约束，推广为所有目标参数下的精确 Perron 约束 `Xh_*=-θh_*、Uh_*=h_d`。未知数与方程同时从 `sm` 降到 `s(m−1)`。本次实现覆盖共享星形 PH、指数、定长跳幅与三类混合状态。
2. 用一个显式解析坐标变换，把受限方程等价为非主首次通过谱的规范化不变对方程。结合已经发表的 MAP 完整 Jordan 谱对应及不变对正则性定理，可以解释并证明目标处的受限 Jacobian 非奇异；不必把非主谱互异当作普遍事实。固定正确谱约束后，剩余未知量的解析性甚至不要求跳幅在零点有指数矩。
3. 临界附近存在“随 `q` 解析的部分 + 一个秩一修正”的局部精确分解。在有限有效二阶矩下，平方根首项还有显式秩一公式。这说明临界困难集中在一个可以独立处理的谱方向；它不是所有矩阵元素彼此独立地变坏。
4. 共享分布之外还可利用跳跃反馈的共同列空间：原非线性问题在选定冻结分支上可从 `sm` 个变量精确降为 `rm` 个源变量；与 Perron 约束组合的局部理论进一步给出 `r(m−1)`。前两种算法已实现，通用双重降维恢复器尚未实现。
5. 新算法在三态 100 位独立参考下，将极小 `q` 时普通 Newton 约 `10^-7` 的真实前向误差降至约 `10^-16`；另有独立精确有理证书，把临界三态候选解的最大元素误差严格界定为 `7.58×10^-17` 以内。

这些结论不意味着已经证明任意初值全局收敛、所有模型统一良态或所有结构上都更快。反例搜索确实推翻了这些过强说法，并发现、修复了本次新实现的两个边界问题。

## 1. 原论文与既有改进：独立审计结论

### 1.1 正确性与价值

原文为 Liu–Xue–Zhang, *Computation of First Passage of Markov Additive Processes*, J. Sci. Comput. 103:81 (2025)，DOI `10.1007/s10915-025-02892-3`。论文以冻结积分项的外迭代计算首次通过矩阵，每次用 ADDA 解混合线性二次矩阵方程。附件进一步加入共享核、完整导数 Newton 与临界守恒约束。

| 审计项 | 结论 | 价值与边界 |
|---|---|---|
| 共享星形 PH 的精确有理消元 | 正确 | 消除重复相位工作，不改变分布；不能推广成“所有 PH 都是正指数混合” |
| 原积分方程完整 Fréchet 导数 | 正确 | 改变了外层线性化，具备实质算法收益；全局性仍需条件 |
| Sylvester 冻结导数逆 | 正确 | 避免显式巨大 Jacobian；完整冻结导数奇异时需要受限逆或回退 |
| `q=0, κ≥0` 守恒降维 | 正确 | 去掉虚假概率亏损方向；不是事后归一化 |
| 原论文零移位边界修复 | 成立 | 第 15 页乘法移位在零阈值时不满足严格不等式 |
| 原文式 (6.4) 的维度和速度处理 | 缺漏真实存在 | 第 21 页原态块应对全体原状态杀死；一般下行速度不能直接改为 −1 |
| 例 1、3 的印刷 `Q` | 确为次生成元 | 第 23、25 页两端行和 −1；必须区分 printed 与 conservative 模型 |

视觉核对了原 PDF 的上述页面。这里指出的是印刷公式、算法及参数的问题，不能推出作者未公开的程序也采用了错误处理。

### 1.2 数值材料是否可信

58 份清单文件哈希全部一致，独立上传 CSV/MD 与包内内容逐字节一致。82 个保存结果全部通过重新组装的 Kronecker PH 方程与未缩放原物理残差检查，最大残差 `9.97594×10^-13`。296 次原始计时数量、每组重复数和中位数吻合。因为每组只保存最后一次的解矩阵，不能进一步声称对 296 次计时各自保存了独立前向精度证据。

代表性 `s=75` 重跑仍得到 73 次外层 LQME 对“两次热启动 + 4 次 Newton”；新 Newton 与独立流体嵌入的解差约 `1.99×10^-15`。原 CSV 中共享核基线与 Newton 的倍率为 `6.774819666…`，两位小数应为 **6.77 倍**，附件摘要的 6.78 是轻微舍入差异。

论文已明确排除了临界 ADDA 的二次收敛情形。附件的标量 `1/k` 反例反驳的是外层迭代的普遍线性收敛/停止精度推断，不是推翻论文所有 ADDA 收敛定理。

完整审计与证据：`audit/audit_zh.md`、`audit/audit_results.json`、`audit/audited_saved_results.csv`。

## 2. 统一模型与必须保留的概率分支

设原状态数为 `s`，可向上通过的 Brownian 与正流体状态数为 `m=s_b+s_u≥1`，其余为下流体状态。记

$$P(U)=\begin{bmatrix}I_m\\U\end{bmatrix},\quad
D=\operatorname{diag}(\sigma^2/2),\quad R=\operatorname{diag}(\mu'),$$

$$F_q(U,X)=DPX^2-RPX+C_qP+\sum_aB_aP\phi_a(X),\qquad
\phi_a(X)=\int_0^\infty e^{zX}\,dF_a(z).$$

`B_a≥0` 表示各类负跳幅的发生强度，`C_q=C_0-qI`，保守模型满足 `C_0+ΣB_a=Q`。目标是首次通过概率对应的矩阵对：`U≥0,U1≤1`，`X` 是适当分支的次生成矩阵；并非任意代数零点。

定义矩阵指数与其 Perron 谱界

$$K(a)=Da^2+Ra+C_0+\sum_r B_r\phi_r(-a),\qquad k(a)=s(K(a)).$$

选择

$$\theta=\max\{a\ge0:k(a)=q\},\qquad K(\theta)h=qh,\quad h>0,$$

并把 `h=(h_*;h_d)` 分块。`q>0` 时正根唯一；`q=0,κ=k'(0)<0` 时必须选最大的正根，不能选零根。

**明确反例。** 单态 Brownian 方差 1、漂移 1、强度 2 的 Exp(1) 负跳跃，`q=0`，平均漂移 −1。`X=0` 的原残差恰为零，但真正目标是

$$X=-\frac{\sqrt{17}-3}{2}\approx-0.5615528.$$

因此无条件强加 `X1=0` 会选错概率分支。见 `results/counterexamples.json`。

## 3. 第一项推进：全参数精确谱约束

### 3.1 谱约束与精确降维

**定理 A。** 在原论文的首次通过目标假设下，

$$\boxed{Xh_*=-\theta h_*,\qquad Uh_*=h_d.}$$

证明可以不用停时技术：取不可约目标 `X` 的正 Perron 向量 `v`、主特征值 `−a`。把原方程右乘 `v` 得 `[K(a)-qI]P(U)v=0`。不可约 Metzler 的非负特征向量必须对应其 Perron 根，故 `k(a)=q`；再由目标分支确定 `a=θ`，向量唯一性给出上式。它也可由经典指数倾斜直接得到。[R2,R3]

更关键的是：任意满足这两个线性约束的 `(U,X)` 都满足

$$F_q(U,X)h_*=[K(\theta)-qI]h=0,$$

不必预先解出矩阵方程。若 `N` 为 `h_*` 的正交零空间基，`N^TN=I`，令

$$Y=\begin{bmatrix}X\\U\end{bmatrix},\quad
c=\begin{bmatrix}-\theta h_*\\h_d\end{bmatrix},\quad
Y=ZN^T+\frac{ch_*^T}{h_*^Th_*},$$

则原方程在该分支上精确等价于

$$\boxed{F_q(U(Z),X(Z))N=0,\qquad Z\in\mathbb R^{s\times(m-1)}.}$$

每行恰好少一个变量，也恰好少一个冗余方程。这不是把一个近似解归一化后宣布成功。`m=1` 时不再需要矩阵 Newton：直接 `X=−θ、U=h_d/h_*`。两态已知真解例给出 `X=−0.7,U=0.4`。

### 3.2 如何严格处理不精确的谱对

固定近似 `(θ,h)` 时，设 `δ=[K(θ)-qI]h`，则仍有精确分解

$$F=FNN^T+\frac{\delta h_*^T}{\|h_*\|_2^2},\quad
\|F\|_F^2=\|FN\|_F^2+\frac{\|\delta\|_2^2}{\|h_*\|_2^2}.$$

这给出两个独立误差来源。Newton 可以消除第一项，却不能修复被冻结谱对的错误。即使完整谱残差只有机器精度，极小 `q` 的 `θ` 仍可能严重失准，所以还必须稳定地求标量根。

### 3.3 受限 Jacobian 非奇异：不仅靠随机试验

先给一个可直接检查的充分条件。记 `G_q(z)=K(-z)-qI`。当 `X` 可对角化，主根简单，且每个非主特征块 `H_b=PV_b` 完整张成 `ker G_q(λ_b)`、其左右零空间满足

$$W_b^*G_q'(\lambda_b)H_b\ \text{可逆},$$

受限 Jacobian 可逆，即使完整 Jacobian 在临界点奇异。证明对 Fréchet 导数使用矩阵函数除差，再用上方恒等块 `P_top=I` 消去特征向量的规范自由度。完整逐步证明见 `spectral/theory_zh.md` 定理 4。

还可以进一步去掉“非主谱可对角化”的限制。固定 `λ=−θ`，在基 `T=[h_*,N]` 中写成

$$T^{-1}XT=\begin{bmatrix}\lambda&b\\0&S\end{bmatrix},\qquad UT=[h_d,Z_d].$$

主 Perron 根与其余谱分离。定义

$$c=b(S-\lambda I)^{-1},\quad V_f=N+h_*c,\quad
H_f=\begin{bmatrix}V_f\\Z_d+h_dc\end{bmatrix}.$$

则 `XV_f=V_fS`、`PV_f=H_f`，且 `N^T(H_f)_top=I`。由于 `Fh_*=0`，

$$\boxed{FN=FV_f=DH_fS^2-RH_fS+C_qH_f+\sum_rB_rH_f\phi_r(S).}$$

反变换为 `b=c(S−λI)、Z_d=(H_f)_d−h_dc`，所以这是显式解析坐标同构。右边是一个规范化的非主不变对方程。MAP 的完整 Jordan 谱对应保证目标包含非主根的完整代数重数；Kressner 的不变对正则性定理于是给出其规范化导数可逆，进而给出受限 Jacobian 可逆。[R2,R4]

这里依赖的是正确首次通过目标、谱分离和完整代数重数，不是“唯一解必有可逆导数”这种错误推理。所有这些条件及被引用定理的适用范围在理论附录逐项写明。

**真正的 Jordan 检验。** 取不可约生成元

$$Q=\begin{bmatrix}-1&1&0\\0&-1&1\\4&0&-4\end{bmatrix},$$

其非主特征值 −3 具有二阶 Jordan 块。各态均取相同的临界 Brownian 加 Exp(1) 跳跃动态。通过标量 Hermite 插值独立构造解，原残差为 `2.78×10^-15`，完整 Jacobian 最小奇异值约 `8.18×10^-17`，受限最小奇异值 `1.200512789`、条件数 `2.9782574`。这验证了旧半单定理不能覆盖的一种实际情形。数据见 `spectral/spectral_validation.json:jordan_model`。

**重尾情形也有一个强结论。** 固定正确谱约束后，`S` 严格 Hurwitz。有限跳跃测度的矩阵变换在左半平面解析，所以受限未知量的局部解析性不要求 `φ` 在零点解析。跨 `q` 的参数光滑性与固定 `q` 下的 Newton 正则性是两个不同问题。

### 3.4 局部 Newton 与预条件器

受限方程解析且导数可逆，标准精确 Newton 在目标附近局部二次收敛。充分精确的不精确 Newton 保持相应局部阶。现有代码仍使用回溯、可行性检查与正 `q` 种子；这些工程措施本身不构成任意初值的全局收敛证明。

冻结导数 `L_0` 保持加权切空间：`Eh_*=0、Vh_*=0` 蕴含 `L_0[V,E]h_*=0`。完整 `L_0` 可逆时，“扩展小右端为 `Ghat N^T` → Sylvester 逆 → 右乘 `N`”就是精确受限逆。若完整 `L_0` 奇异，这个推论不能用；本次发现并修复了纯 Brownian、无跳跃临界模型的此边界，代码会明确退到无预条件 GMRES。

## 4. 第二项推进：临界非光滑性集中在秩一部分

### 4.1 有限二阶矩下的平方根参数

令 `πQ=0,π1=1`，`m_{j,r}=E[J_r^j]`，

$$A_0=R-\sum_r m_{1,r}B_r,\qquad
Qv=-A_0\mathbf1,\quad\pi v=0\quad(\kappa=0),$$

$$\beta_0=\pi\left[\left(D+\frac12\sum_r m_{2,r}B_r\right)\mathbf1+A_0v\right].$$

当有效二阶矩有限且 `β0>0`，有

$$k(\theta)=\beta_0\theta^2+o(\theta^2),\qquad
\theta(q)\sim\sqrt{q/\beta_0}.$$

PH、定长及更一般具有所需解析邻域的跳幅，进一步给出关于 `θ` 的解析展开。原变量对 `q` 的导数通常发散，但对 `θ` 的导数可以有有限极限。这解释为什么把所有方向交给同一个近奇异 Newton 系统会损失精度。

### 4.2 临界首项有显式秩一公式

设 `ℓ^TX0=0,ℓ^T1=1`，把 `v=(v_*;v_d)` 分块。在上述可微性条件下，

$$\boxed{
X_\theta'(0)=-(\mathbf1+X_0v_*)\ell^T,\qquad
U_\theta'(0)=(v_d-U_0v_*)\ell^T.}$$

堆叠方向 `[X'_θ;U'_θ]` 因而秩至多 1，并且属于完整临界 Jacobian 的核。对任意非零非主谱方向，一阶变化为零；变化集中在主谱方向。代入加权约束的导数给出上式，受限正则性保证唯一。

三态临界指数例中 `β0=2.5、v=(2/3,2/3,−4/3)`。显式秩一公式与独立线性化求解的方向差约 `6.11×10^-16`。它给出低成本预测器

$$Y(q)\approx Y(0)+\sqrt{q/\beta_0}\,Y'_\theta(0).$$

这不是 `X0−θI`；后者没有正确的非对角变化，也不能恢复 `U` 的变化。预测器也不是有限 `q` 的精确解，余项通常为 `O(q)`。三态测试中，`q=10^-8,10^-10` 用秩一预测器将目标修正从 2 步减少至 1 步；这不被表述为普遍迭代次数保证。

### 4.3 更强的局部精确分解

非主规范化不变对 `(H_f(q),S(q))` 随 `q` 解析。设 `V_f=(H_f)_top`，在 `q=0` 的邻域构造

$$V_0(q)=[\mathbf1,V_f],\quad
X_{\rm reg}=V_0\operatorname{diag}(0,S)V_0^{-1},\quad
U_{\rm reg}=[\mathbf1_d,(H_f)_d]V_0^{-1}.$$

这些是关于 `q` 解析的矩阵，`q=0` 时等于目标。真实基取 `V=[h_*,V_f]`、`\ell_q^T=e_1^TV^{-1}`，则

$$\boxed{X-X_{\rm reg}=(-\theta h_*-X_{\rm reg}h_*)\ell_q^T,}$$

$$\boxed{U-U_{\rm reg}=(h_d-U_{\rm reg}h_*)\ell_q^T.}$$

证明是直接右乘共同的非主基 `V_f` 和主向量 `h_*`。这意味着所有非解析的临界依赖可以包含在一个堆叠秩一修正内。**有限 `q` 的 `Y(q)−Y(0)` 一般不是秩一；减去随 `q` 变化的解析部分才是。** 此结果基于经典谱理论的具体组合推导，发表级新颖性还需逐条查重。

### 4.4 必须否定的普遍平方根律

有限 Lévy 测度只保证跳跃频率有限，不保证二阶矩有限。取 Pareto 跳幅，尾指数 `α∈(1,2)`，临界漂移下

$$k(\theta)\sim c\theta^\alpha,\qquad
\theta(q)\sim(q/c)^{1/\alpha}.$$

本次 `α=3/2` 实验的对数斜率收敛到 `2/3`，不是 `1/2`。这不破坏固定谱约束后剩余方程的解析性，却破坏关于 `q` 的普遍平方根参数化。见 `results/counterexamples.json`。

## 5. 标量谱参数怎样算到可信精度

### 5.1 避免在近零特征值中直接相减

直接用通用特征值程序计算 `k(θ)−q`，其绝对舍入误差会淹没极小 `q`。在三态例，`q=10^-16` 时常规谱求根得到的 `θ` 相对误差约为 1，虽然特征方程残差只有 `10^-16` 量级。固定这个错误谱对做约束 Newton，最终原残差仍可能很小而前向误差约 `10^-8`。

保守模型下写

$$K(\theta)=Q+\theta A(\theta),\quad
A(\theta)=A_0+\theta A_1(\theta),$$

$$A_1(\theta)=D+\sum_rB_r\frac{\phi_r(-\theta)-1+m_{1,r}\theta}{\theta^2}.$$

用平稳向量 `π`，解边框系统

$$\begin{bmatrix}K(\theta)-qI&-\mathbf1\\\pi&0\end{bmatrix}
\begin{bmatrix}v\\a\end{bmatrix}
=\begin{bmatrix}-A(\theta)\mathbf1\\0\end{bmatrix},\qquad h=\mathbf1+\theta v.$$

其稳定标量残差为

$$\boxed{r(\theta;q)=\kappa\theta+\beta(\theta,q)\theta^2-q,\quad
\beta=\pi[A_1(\theta)\mathbf1+A(\theta)v].}$$

精确算术下 `[K(θ)−qI]h=r1`。对 PH，令 `S=−T`，二阶余项可直接写成

$$\frac{\phi(-\theta)-1+m_1\theta}{\theta^2}
=\alpha(S+\theta I)^{-1}S^{-1}\mathbf1,$$

避免小数相减。定长分布用稳定的指数余项级数；不是依靠把极小数字随意舍为零。

本次稳定标量程序实现的是 PH、指数和定长三类；在零点启动所用二阶余项有限。Pareto 反例另用高精度标量核，尚未实现任意重尾分布的通用求根器。

本次有意构造的临界模型可以输入解析已知的 `κ=0`。一般数据必须计算或认证真实漂移，不能擅自把一个很小但非零的漂移改为零。数据的临界性误差本身也会影响极小 `q`。

### 5.2 发现并修复 Schur 极点问题

稳定标量式正确，不代表其 Schur 补在整个正轴无极点。最初“不断扩大上界，直到残差正且向量正”的策略，在 500 个跨度较大的合法随机模型中失败 371 次。失败模型和旧代码完整保存，不以新版覆盖。

修复用的是严格符号命题：根左侧 `qI−K(θ)` 是非奇异 M 矩阵，因此边框解必满足 `h>0、r<0`；当 `h>0` 时，Collatz–Wielandt 保证 `r` 与 `k(θ)−q` 同号。因此非正 `h` 或边框奇异点应视作右侧边界并收缩，而不是继续扩大。以此做保护二分，再使用局部插值。

同一 500 个模型修复后全部成功，0 次需要直接谱 fallback，最多 55 次二分。与独立常规谱根的最大相对差 `6.413×10^-10`；该差是算法一致性，不是已知真值的误差。极小 `q` 的真正相对精度另外由 100 位参考验证。

源文件与旧失败：`src/perron_anchor.py`、`audit/perron_audit.py`、`audit/perron_stable_only_failures.json`、`audit/perron_anchor_before_bracket_repair.py`。

## 6. 第三项推进：低秩源变量与双重精确降维

采用同一行缩放后，若各跳跃矩阵具有共同因子

$$B_a^{(n)}=LR_a,\quad L\in\mathbb R^{s\times r},\qquad
 g(y)=\sum_aR_aP\phi_a(X),$$

则 `F(y)=A_0(y)+L g(y)`。不同跳幅可以共享同一个反馈空间；这里压缩的是强度矩阵的列空间，不是把不同 Markov 状态混同。

### 6.1 线性小核心与原算法的慢模态

令 `H_g=g'(y)`、`L_0=A_0'(y)`，假设 `L_0` 可逆，定义

$$A=-L_0^{-1}(W\mapsto LW),\quad C=H_gA,\quad b=-L_0^{-1}F.$$

Newton 方向精确为

$$\boxed{\delta=b+A(I-C)^{-1}H_gb.}$$

跳跃导数秩至多 `rm`；`AH_g` 与 `C` 的非零特征值及代数重数相同。在目标解处 `AH_g` 就是原外迭代的导数，因此所有非零慢模态都存在于这个小核心中。

这只是相对冻结部分的低秩修正，不是说完整 Jacobian 本身低秩。显式构造 `A` 仍需成本，因而不保证更快。

### 6.2 整个非线性未知量也可以减少

设选定冻结分支满足

$$A_0(\Psi(w))+Lw=0.$$

原问题在该分支上局部等价于

$$\boxed{w=g(\Psi(w)),\qquad y=\Psi(w).}$$

未知数从 `sm` 减为 `rm`，导数正是小核心 `C`。已实现的源 Newton 在 16 个新模型上全部 3–7 步收敛，最大独立原残差 `4.04×10^-13`。源 Newton 与完整变量 Newton 的目标相同，但非线性恢复导致每步迭代点一般不同。

### 6.3 与 Perron 约束组合

在 `Xh_*=−θh_*、Ph_*=h` 上，源变量还满足已知线性条件

$$\boxed{w h_*=c_h:=\sum_aR_ah\phi_a(-\theta).}$$

若受限冻结方程具有可逆导数及所选局部分支 `Ψ_C`，就得到

$$w=g(\Psi_C(w)),\quad wh_*=c_h,\qquad
\boxed{\text{非线性未知数}=r(m-1).}$$

这是本次最有潜力的组合方向之一：源空间减少状态维度，谱约束消除临界方向。**代数与局部等价定理已经证明，通用组合算法尚未实现。** 不能把无约束 ADDA 恢复器自动当作受限恢复器。

### 6.4 正性与全局性只能在条件下保证

非负因子 `L,R_a`、`−L_0^{-1}≥0`、`ρ(C)<1` 给出 `−F'^{-1}≥0`；再加上下界初值与非负二阶余项，可证明单调 Newton 留在目标下方。有限个非负 Neumann 项也保持下界，适合需要分量正性保护的内迭代。

普通秩分解可能含负系数，不自动保留小核心正性；范数很小的 Krylov 误差也不保证接近零的概率分量为非负。任意可行初值的全步 Newton 存在一态反例。完整证明和反例见 `frontier/frontier_zh.md`。

## 7. 从小残差推进到严格前向误差证书

对有理中心 `c`、有理近似逆 `Y`、半径 `r` 的闭球，若精确区间计算证明

$$\eta\ge\|YF(c)\|_\infty,\quad
\gamma\ge\sup_{x\in B}\|I-YF'(x)\|_\infty,\quad
\gamma<1,\quad\eta+\gamma r<r,$$

则 `x−YF(x)` 是球内压缩自映射。球内存在唯一零点，且

$$\boxed{\|x_*-c\|_\infty\le\eta/(1-\gamma).}$$

本次三态临界模型参数为 `Q_ii=−1,Q_ij=1/2`，`μ=(2,2,−1)`，`σ²=(1,0,0)`，各态强度 1 的 Exp(1) 跳跃。写

$$X=\begin{bmatrix}-a&a\\b&-b\end{bmatrix},\quad U=[u,1-u].$$

独立候选解为

$$a=0.3772530819106576,\quad b=0.5247973857434737,\quad
u=0.5473667657468261.$$

全部验证运算使用 `Fraction` 的精确有理区间，没有拿浮点条件数估计代替证明。结果为 `r=10^-16、γ≤1.401×10^-15`。对精确十进制中心误差界为 `5.24×10^-17`；再严格计入实际 binary64 存储的偏移后，

$$\boxed{\text{参数及 }(X,U)\text{ 最大元素误差}\le7.58\times10^{-17}.}$$

若使用最大绝对行和矩阵范数，可乘至多 2。这个证书属于该独立候选中心，不应不加说明地套用到另一份浮点输出上。

四个正 `q` 完整六维证书与此临界三维证书均已从保存的精确分数收据重新验证。它们证明的是具体模型的存在、局部唯一性和误差上界，不是对所有大矩阵都完成了自动认证。

## 8. 新数值实验：结果、规模与不利证据

### 8.1 100 位真值比较

下表误差为 `max(||U−U_ref||∞,||X−X_ref||∞)`，在转换参考解到 float64 之前用 100 位数计算。目标为上节三态模型；普通 Newton 使用完整稠密精确 JVP 组装的 Jacobian，停止阈值 `10^-13`。谱约束方法包含其初始化，不把谱根计算排除在算法之外。

| q | 普通完整 Newton 真误差 | 流体嵌入真误差 | 谱约束 Newton 真误差 |
|---:|---:|---:|---:|
| 0.01 | 1.635e-15 | 1.246e-15 | 3.090e-16 |
| 1e-06 | 5.641e-13 | 2.768e-14 | 1.577e-16 |
| 1e-12 | 8.767e-09 | 7.838e-11 | 1.624e-16 |
| 1e-20 | 2.230e-07 | 失败（保留记录） | 9.463e-17 |
| 1e-28 | 2.231e-07 | 失败（保留记录） | 1.073e-16 |
| 0 | 2.231e-07 | 失败（保留记录） | 1.110e-16 |

“失败”是本次重实现返回溢出/非有限数的实际记录，不表示所有流体嵌入变体都会失败。非临界三态模型中，流体嵌入仍然准确。不能据此抹去其在小 PH 问题上的效率优势。

### 8.2 固定模型的近临界条件数与修正次数

九态保守三对角 `Q`、星形十阶 PH、强度 `1/3`、`κ=0`。两种 Newton 使用同一个 `q_seed=10^-3` 的种子，表中更新数不含共同种子；条件数为行缩放后导数在正交坐标中的 2 范数条件数。

| q | 完整 Jacobian 条件数 | 谱约束后条件数 | 普通 Newton 更新 | 谱约束 Newton 更新 |
|---:|---:|---:|---:|---:|
| 0.01 | 8.613e+01 | 18.0047 | 5 | 4 |
| 1e-06 | 7.911e+03 | 21.0870 | 9 | 4 |
| 1e-12 | 7.866e+06 | 21.1172 | 16 | 4 |
| 1e-20 | 7.866e+10 | 21.1173 | 18 | 4 |
| 0 | 奇异（理论） | 21.1173 | 18 | 4 |

`q=0` 的完整 Jacobian 理论奇异，浮点 SVD 给出的有限巨大数不应被当作真实有限条件数。受限数值约 21.1173。

![谱约束的条件数与真实前向误差](figures/perron_accuracy.png)

### 8.3 更广覆盖及准确计数

| 试验 | 实际覆盖 | 结论及限制 |
|---|---:|---|
| 原保存结果审计 | 82 项、296 次原计时 | 82 个保存矩阵通过独立残差；不称为 296 个独立真值实验 |
| 新谱标量求根压力测试 | 500 个随机模型 | 修复后全过；只统计谱根，不是 500 个完整矩阵解 |
| 新谱约束随机矩阵求解 | 30 个模型 | 正/零/负漂移、三类跳幅及多种 q；30/30 收敛，最大原残差约 4.89×10^-15 |
| 规模与分支检验 | 29 个配置 | 含 15/30/60 态、9 个近临界规模组合、三种漂移、印刷次生成模型、m=1 已知真解 |
| 新低秩多分布矩阵求解 | 120 个随机模型 | 4–11 次完整 Newton 更新；最大原残差 9.74×10^-13 |
| 新非线性源 Newton | 16 个模型 | 3–7 次更新；最大原残差 4.04×10^-13 |
| 严格有理区间证书 | 5 个模型 | 全部通过；临界三态与部分其他试验重复，不跨分支重复相加 |

另外保存了导数/块函数/小核心谱一致性、秩一预测、Neumann 部分和、已知标量反例及纯 Brownian 边界试验。上述类别有交叉，不合并成一个看似更大的“独立样本总数”。

### 8.4 负面结果决定算法选择

- **弱混合破坏跨模型统一良态。** 将三态 `Q` 乘以 `ε`，当 `ε` 从 1 降到 `10^-5`，主约束后的 Jacobian 条件数仍增长约 `1/ε`。原因是另一条非主谱也趋近零，需要多模态处理；这不反驳固定模型下 `q→0` 的有界性。
- **低秩显式核心并不总快。** 60 态双分布例从 2400 维降至 80 维，但显式核心 Newton 中位数 0.11719 秒，矩阵自由 GMRES 0.02465 秒，前者约慢 4.75 倍。显式构造多列 Sylvester 逆的成本超过收益。
- **完整冻结逆可能奇异。** 纯 Brownian 临界无跳跃例，全冻结逆失效而受限方程良态；修复后的回退 4 步收敛。
- **临界高精度依赖正确输入结构。** 如果漂移被近似而没有误差控制，再稳定的求根也不能恢复不存在于输入中的精确信息。

![重尾和弱混合的反例](figures/limits_and_counterexamples.png)

## 9. 40 项研究命题与猜想的筛选记录

下面是本次合并去重后的研究问题清单，不把既有定理的直接推论包装成未见过的新猜想。每项给出证明、代码证据或明确的未解决状态。各分支更细的子问题表分别保存在 `spectral/theory_zh.md` 与 `frontier/conjectures.json`。

| 编号 | 研究命题 | 结论 | 证明或检验及边界 |
|---|---|---|---|
| C01 | 共享有限分布族能精确改写为 Σ B_r P φ_r(X) | 已证 | 按分布测度线性性；附件星形核独立核验通过；`audit/audit_zh.md; audit/audit_results.json` |
| C02 | 任意有限 PH 分布都是正指数混合 | 已否定 | Erlang-2 在零点密度为0、初始密度导数为正；`results/counterexamples.json` |
| C03 | 目标对对所有适用 q 均满足 Xh*=−θh*、Uh*=h_d | 已证 | 取正确最大Perron根与首次通过目标分支；`spectral/theory_zh.md 定理1` |
| C04 | 加权约束可精确删去每行一个未知量及一个方程 | 已证 | Fh*=0；近似谱对必须另计残差；`spectral/theory_zh.md 定理2; results/q_sweep.json` |
| C05 | m=1 时完整矩阵对只需谱根和谱向量 | 已证 | X=−θ、U=h_d/h*；两态已知真解验证；`results/regimes.json` |
| C06 | q=0 时无论漂移都可强制普通守恒 | 已否定 | 负漂移标量 X=0 是错误概率分支，虽原残差恰为0；`results/counterexamples.json:wrong_conservation_branch` |
| C07 | 机器精度特征方程残差足以保证极小q的θ相对精度 | 已否定 | 常规谱求根 q=10^-16 时θ几乎完全失准；`results/counterexamples.json:naive_eigen_roots` |
| C08 | Perron根可用无消减的κθ+βθ²−q计算 | 已证 | 保守Q、稳定一二阶核余项和边框解；100位参考验证；`src/perron_anchor.py; results/high_precision.json` |
| C09 | 稳定Schur标量函数在整个正轴无极点 | 已否定 | 旧策略500例中371失败，完整旧代码及模型保留；`audit/perron_stable_only_failures.json` |
| C10 | 正向量符号可给绕过Schur极点的全局括根判据 | 已证 | 根左侧M矩阵，正h时Collatz同号；修复后500/500；`audit/perron_review_zh.md; audit/perron_audit_results.json` |
| C11 | 完整冻结导数可逆时，限制与其逆可精确交换 | 已证 | 加权零和切空间不变且域值维数相同；`spectral/theory_zh.md 命题3` |
| C12 | 受限冻结逆存在就可无条件使用完整Sylvester逆 | 已否定 | 纯Brownian临界无跳跃：完整逆奇异而受限逆可逆；`audit/frozen_inverse_singular_boundary_after_repair.json` |
| C13 | 非主谱半单正则条件保证受限Jacobian非奇异 | 已证 | 除差公式及P_top=I规范消元；`spectral/theory_zh.md 定理4` |
| C14 | 正确MAP目标允许Jordan非主谱时受限Jacobian仍正则 | 已证 | 显式fast不变对坐标；Kressner定理10与MAP完整Jordan谱对应；`spectral/theory_zh.md 定理4b; spectral/spectral_validation.json:jordan_model` |
| C15 | 固定正确anchor后，有限测度重尾的受限残差仍局部解析 | 已证 | 只需在严格Hurwitz fast谱附近评价矩阵变换；`spectral/theory_zh.md 定理4b` |
| C16 | 固定模型且非主谱分离时，q趋临界的受限条件数可有界 | 已证 | 受限导数连续、目标处可逆；九态q扫描独立支持；`results/q_sweep.json; spectral/theory_zh.md` |
| C17 | 一次主谱约束使所有模型统一良态 | 已否定 | Q乘ε后另一个根趋零，受限条件数仍约1/ε；`results/counterexamples.json:small_gap` |
| C18 | 只要跳跃频率有限，临界θ总是sqrt(q) | 已否定 | Pareto α=3/2 的指数为2/3；`results/counterexamples.json:heavy_tail` |
| C19 | 有限有效二阶矩且β0>0时有θ~sqrt(q/β0) | 已证 | Perron二阶展开与标量反演；`spectral/theory_zh.md` |
| C20 | PH/定长等解析核下，以θ为参数可得临界局部解析展开 | 已证 | q=k(θ)与受限隐函数定理；不能推广成所有重尾参数解析；`spectral/theory_zh.md` |
| C21 | 可微临界分支的首阶方向具有显式堆叠秩一形式 | 已证 | Poisson方程、首次通过平稳向量与受限唯一性；`spectral/spectral_validation.json; spectral/theory_zh.md` |
| C22 | 临界主变化可以普遍只用X0−θI表示 | 已否定 | 真实导数含非对角和U变化；三态公式直接反例；`spectral/spectral_validation.json` |
| C23 | 有限q的整个Y(q)−Y(0)必为秩一 | 已否定 | q=10^-3总增量第二奇异值约5.07e-4；`spectral/spectral_validation.json:exact_rank_one_split` |
| C24 | 局部可精确分为q解析部分与一个堆叠秩一修正 | 已证 | 固定fast规范、局部谱分离；右乘共同fast基和h*即证；`spectral/theory_zh.md 式26a; spectral/spectral_validation.json` |
| C25 | 秩一预测器在近临界重复求解中能减少修正步数 | 数值支持 | 三态q=10^-8,10^-10从2步到1步；不作普遍速度断言；`spectral/spectral_validation.json` |
| C26 | 已知正确多列不变对可进一步精确消除多个慢模态 | 已证 | 顶部满列秩，XV=VS、UV=H_d蕴含FV=0；自动选择仍开放；`spectral/theory_zh.md 多慢模态定理` |
| C27 | 共同跳跃列空间宽度r给出rank J_jump≤rm | 已证 | 每个输出列都属于range L；多分布仍成立；`frontier/frontier_zh.md 定理1; frontier/frontier_results.json` |
| C28 | Newton小核心精确包含原外迭代所有非零局部慢谱 | 已证 | Woodbury消元、AB与BA非零谱等价；外迭代等式在解处；`frontier/frontier_zh.md 定理2–3` |
| C29 | 不只线性修正，整个非线性问题可局部降到rm源变量 | 已证 | 冻结分支存在且一致选择；16个源Newton模型验证；`frontier/frontier_zh.md 定理4; frontier/source_newton_results.json` |
| C30 | 源变量与Perron约束可组合为r(m−1)维非线性方程 | 已证 | 需受限冻结局部分支；通用组合实现尚未完成；`frontier/frontier_zh.md 定理4B` |
| C31 | 任意普通低秩因子分解都保留小核心非负性 | 已否定 | 带符号规范变换得到负核心元素；正性需非负因子；`frontier/frontier_results.json:linear_tests` |
| C32 | 显式小核心一定比矩阵自由GMRES快 | 已否定 | s60双族2400→80维仍约慢4.75倍；`frontier/frontier_results.json:timings` |
| C33 | 非负因子、负冻结逆非负及ρ(C)<1可保证条件单调Newton | 已证 | 还需下界初值与非负二阶余项，不是所有模型自动满足；`frontier/frontier_zh.md 定理5` |
| C34 | 任意概率可行初值都能安全采用完整Newton步 | 已否定 | 合法一态例从x=0一步跳到正数，违反次生成性；`frontier/frontier_results.json:counterexamples` |
| C35 | 足够小的范数型Krylov相对误差保证分量非负 | 已否定 | 近零分量可被极小范数误差改变符号；`frontier/frontier_results.json:counterexamples` |
| C36 | 条件下有限个非负Neumann项可保持目标下界 | 已证 | 部分和与线性余项均非负；固定项数不保证二次收敛；`frontier/frontier_zh.md 定理6` |
| C37 | 临界三态可给出严格机器精度前向误差证书 | 严格证书 | Fraction区间自映射与压缩，binary64最大元素界≤7.58e-17；`frontier/critical_rational_certificate.json; audit/final_certificate_recheck.json` |
| C38 | 机器精度原残差意味着机器精度前向误差 | 已否定 | 100位参考及原标量临界反例同时否定；`results/high_precision.json; audit/audit_results.json` |
| C39 | 任意初值、自动多模态选择并保持概率分支的通用全局Newton | 开放 | 局部正则性、谱根全局括根均不自动给矩阵Newton全局收敛；`spectral/theory_zh.md; frontier/frontier_zh.md` |
| C40 | 一般大规模非PH模型可经济地端到端认证谱根和矩阵前向误差 | 开放 | 已完成5个有理小模型证书，尚缺可扩展验证器；`frontier/frontier_zh.md; research roadmap` |

## 10. 正确评价“突破”与论文价值

最强的潜在论文主线是：**用稳定的 Perron 参数化把首次通过积分方程的奇异谱方向显式剥离，再证明剩余问题正则，并给出精度可核验的算法。** “原附件尚缺一般受限 Jacobian 理论”这一缺口，本次通过非主不变对坐标与已有两条谱定理建立了具体桥梁。

有潜力的独立第二主线是低秩源方程：它同时统一非线性未知量降维、Newton 核心、原外迭代慢模态和正性充分条件。双重降维 `r(m−1)` 可作为二者的结合点，但通用算法尚需实际实现与比较。

本次没有把 Esscher 变换、Woodbury 公式、非线性不变对、临界 shift 或区间认证原理称为新发明。相关先例包括 MAP Jordan 链（2010）、不变对 Newton（2009）、近临界 Riccati 子空间 shift（2013）、一般非线性谱消去（2013）以及同作者混合 Brownian 高分量精度算法（2025）。这些文献限制了“首次”的表述，却不否定本次针对原积分方程的具体定理、稳定实现和反例价值。[R2–R8]

若推进正式论文，优先完成：通用双重降维恢复器；受限快谱坐标中非 PH 核的误差可控积分；多慢模态自动选择与分支保护；大规模稀疏模型；谱根和矩阵修正联动的端到端证书；与现有高分量精度 doubling/shift 方法在同模型同停止标准下比较。尚未证明所有这些任务都能合并为任意初值的全局算法。

## 11. 复现方式与文件导航

运行环境：Python 3.12.16，NumPy 2.3.5，SciPy 1.17.0；依赖版本见 `requirements.txt`。全部矩阵主实验使用 float64，BLAS/OMP
单线程。100 位参考使用 mpmath；严格证书使用整数分数。

从仓库根先进入 `map-first-passage/`，再执行：

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python research/run_research.py --quick
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python research/run_research.py --all
```

快速入口重做关键 100 位精度对照、反例、证书收据验证和图表；全入口还运行原材料审计、500
个谱根、完整谱约束与低秩/源实验。完整实验可能需要数分钟到更久，具体取决于硬件。没有内置网络调用或自动安装。

| 路径 | 用途 |
|---|---|
| `src/perron_anchor.py` | 稳定谱根、正向量括根保护、谱约束 Newton、条件数工具 |
| `src/run_anchor_experiments.py` | 100 位参考、q 扫描、规模/漂移与随机矩阵实验 |
| `src/counterexamples.py` | 重尾、弱混合、错误概率分支、错误谱参数等反例 |
| `spectral/theory_zh.md` | 谱约束、一般非主谱正则性、秩一结构、完整证明与假设 |
| `spectral/explore_spectral.py` | 独立谱恒等式、预测器与结构检查 |
| `frontier/frontier_zh.md` | 低秩源方程、正性条件与严格证书理论 |
| `frontier/lowrank_map.py` | 多分布、低秩 Newton 及非线性源 Newton 实现 |
| `frontier/verify_certificates.py` | 从保存的精确分数重验证书 |
| `audit/audit_zh.md` | 原论文与附件的独立审计 |
| `audit/perron_review_zh.md` | 新算法的独立反例搜索和修复验证 |
| `results/` | 原始 JSON、NPZ、失败记录、环境信息 |
| `Conjecture_Ledger_ZH.md` | 40 项问题的独立清单 |

主报告中的理论证明和数值结论已分别落盘。仓库复用既有基线目录，并保留原论文DOI与摘要；原论文PDF、提取全文和原页截图不公开。原始58文件审计是对上传包的历史核验；当前清单验证与可选附件比较的区别见本目录README。

## 参考文献与来源

- **R1.** Liu, C., Xue, J., Zhang, J. (2025). *Computation of First Passage of Markov Additive Processes*. Journal of Scientific Computing 103:81. [DOI](https://doi.org/10.1007/s10915-025-02892-3)。以用户上传 PDF 为审计版本。
- **R2.** D'Auria, B., Ivanovs, J., Kella, O., Mandjes, M. (2010). *First Passage of a Markov Additive Process and Generalized Jordan Chains*. J. Appl. Probab. 47:1048–1057. [DOI](https://doi.org/10.1239/jap/1294170518)。Theorem 1 给出完整 Jordan 谱对应。
- **R3.** Klusik, P., Palmowski, Z. (2014; online 2012). *A Note on Wiener–Hopf Factorization for Markov Additive Processes*. J. Theor. Probab. 27:202–219. [DOI](https://doi.org/10.1007/s10959-012-0425-4)。指数倾斜与矩阵指数变换。
- **R4.** Kressner, D. (2009). *A block Newton method for nonlinear eigenvalue problems*. Numer. Math. [DOI](https://doi.org/10.1007/s00211-009-0259-x)，[机构作者稿](https://www.sam.math.ethz.ch/sam_reports/reports_final/reports2009/2009-05_fp.pdf)。Theorem 10 与 Remark 11 的规范化不变对正则性。
- **R5.** Effenberger, C. (2013). *Robust Successive Computation of Eigenpairs for Nonlinear Eigenvalue Problems*. SIAM J. Matrix Anal. Appl. [DOI](https://doi.org/10.1137/120885644)，[机构作者稿](https://www.epfl.ch/labs/mathicse/wp-content/uploads/2018/10/27.2012_CE.pdf)。一般非线性不变对消去。
- **R6.** Iannazzo, B., Poloni, F. (2013). *A Subspace Shift Technique for Nonsymmetric Algebraic Riccati Equations*. Numer. Linear Algebra Appl. 20:440–452. [预印本](https://arxiv.org/abs/1011.1363)。近临界子空间处理。
- **R7.** Bini, D., Latouche, G., Meini, B. (2022). *Numerical Solution of a Matrix Integral Equation Arising in Markov-Modulated Lévy Processes*. SISC 44:A2669–A2690. [作者稿](https://people.dm.unipi.it/bini/mmlp_rev.pdf)，[DOI](https://doi.org/10.1137/21M1436543)。冻结积分和二次方程框架。
- **R8.** Liu, C., Xue, J. (2025). *Efficient computation of Wiener–Hopf factorization of Markov-modulated Brownian motion*. Math. Comp. 94:2367–2408. [DOI](https://doi.org/10.1090/mcom/4055)。无减法与高分量相对精度的相关先例。
- **R9.** Rump, S. (2010). *Verification methods: rigorous results using floating-point arithmetic*. Acta Numerica. [作者稿](https://www.tuhh.de/ti3/rump/intlab/ActaNumerica2010.pdf)。验证数值方法背景；本次验证器使用精确有理区间。

文献检索截至研究日期，采用出版方、作者稿和机构稿核对核心先例；未把搜索没有找到同构组合当作全球新颖性的证明。
