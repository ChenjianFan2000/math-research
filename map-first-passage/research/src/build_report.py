"""Compile the Chinese synthesis and a deduplicated forty-item question ledger."""
from pathlib import Path
from collections import Counter
import json
R=Path(__file__).resolve().parents[1]
# Status concerns the precise statement in this row, including its assumptions.
rows=[
('共享有限分布族能精确改写为 Σ B_r P φ_r(X)','已证','按分布测度线性性；附件星形核独立核验通过','audit/audit_zh.md; audit/audit_results.json'),
('任意有限 PH 分布都是正指数混合','已否定','Erlang-2 在零点密度为0、初始密度导数为正','results/counterexamples.json'),
('目标对对所有适用 q 均满足 Xh*=−θh*、Uh*=h_d','已证','取正确最大Perron根与首次通过目标分支','spectral/theory_zh.md 定理1'),
('加权约束可精确删去每行一个未知量及一个方程','已证','Fh*=0；近似谱对必须另计残差','spectral/theory_zh.md 定理2; results/q_sweep.json'),
('m=1 时完整矩阵对只需谱根和谱向量','已证','X=−θ、U=h_d/h*；两态已知真解验证','results/regimes.json'),
('q=0 时无论漂移都可强制普通守恒','已否定','负漂移标量 X=0 是错误概率分支，虽原残差恰为0','results/counterexamples.json:wrong_conservation_branch'),
('机器精度特征方程残差足以保证极小q的θ相对精度','已否定','常规谱求根 q=10^-16 时θ几乎完全失准','results/counterexamples.json:naive_eigen_roots'),
('Perron根可用无消减的κθ+βθ²−q计算','已证','保守Q、稳定一二阶核余项和边框解；100位参考验证','src/perron_anchor.py; results/high_precision.json'),
('稳定Schur标量函数在整个正轴无极点','已否定','旧策略500例中371失败，完整旧代码及模型保留','audit/perron_stable_only_failures.json'),
('正向量符号可给绕过Schur极点的全局括根判据','已证','根左侧M矩阵，正h时Collatz同号；修复后500/500','audit/perron_review_zh.md; audit/perron_audit_results.json'),
('完整冻结导数可逆时，限制与其逆可精确交换','已证','加权零和切空间不变且域值维数相同','spectral/theory_zh.md 命题3'),
('受限冻结逆存在就可无条件使用完整Sylvester逆','已否定','纯Brownian临界无跳跃：完整逆奇异而受限逆可逆','audit/frozen_inverse_singular_boundary_after_repair.json'),
('非主谱半单正则条件保证受限Jacobian非奇异','已证','除差公式及P_top=I规范消元','spectral/theory_zh.md 定理4'),
('正确MAP目标允许Jordan非主谱时受限Jacobian仍正则','已证','显式fast不变对坐标；Kressner定理10与MAP完整Jordan谱对应','spectral/theory_zh.md 定理4b; spectral/spectral_validation.json:jordan_model'),
('固定正确anchor后，有限测度重尾的受限残差仍局部解析','已证','只需在严格Hurwitz fast谱附近评价矩阵变换','spectral/theory_zh.md 定理4b'),
('固定模型且非主谱分离时，q趋临界的受限条件数可有界','已证','受限导数连续、目标处可逆；九态q扫描独立支持','results/q_sweep.json; spectral/theory_zh.md'),
('一次主谱约束使所有模型统一良态','已否定','Q乘ε后另一个根趋零，受限条件数仍约1/ε','results/counterexamples.json:small_gap'),
('只要跳跃频率有限，临界θ总是sqrt(q)','已否定','Pareto α=3/2 的指数为2/3','results/counterexamples.json:heavy_tail'),
('有限有效二阶矩且β0>0时有θ~sqrt(q/β0)','已证','Perron二阶展开与标量反演','spectral/theory_zh.md'),
('PH/定长等解析核下，以θ为参数可得临界局部解析展开','已证','q=k(θ)与受限隐函数定理；不能推广成所有重尾参数解析','spectral/theory_zh.md'),
('可微临界分支的首阶方向具有显式堆叠秩一形式','已证','Poisson方程、首次通过平稳向量与受限唯一性','spectral/spectral_validation.json; spectral/theory_zh.md'),
('临界主变化可以普遍只用X0−θI表示','已否定','真实导数含非对角和U变化；三态公式直接反例','spectral/spectral_validation.json'),
('有限q的整个Y(q)−Y(0)必为秩一','已否定','q=10^-3总增量第二奇异值约5.07e-4','spectral/spectral_validation.json:exact_rank_one_split'),
('局部可精确分为q解析部分与一个堆叠秩一修正','已证','固定fast规范、局部谱分离；右乘共同fast基和h*即证','spectral/theory_zh.md 式26a; spectral/spectral_validation.json'),
('秩一预测器在近临界重复求解中能减少修正步数','数值支持','三态q=10^-8,10^-10从2步到1步；不作普遍速度断言','spectral/spectral_validation.json'),
('已知正确多列不变对可进一步精确消除多个慢模态','已证','顶部满列秩，XV=VS、UV=H_d蕴含FV=0；自动选择仍开放','spectral/theory_zh.md 多慢模态定理'),
('共同跳跃列空间宽度r给出rank J_jump≤rm','已证','每个输出列都属于range L；多分布仍成立','frontier/frontier_zh.md 定理1; frontier/frontier_results.json'),
('Newton小核心精确包含原外迭代所有非零局部慢谱','已证','Woodbury消元、AB与BA非零谱等价；外迭代等式在解处','frontier/frontier_zh.md 定理2–3'),
('不只线性修正，整个非线性问题可局部降到rm源变量','已证','冻结分支存在且一致选择；16个源Newton模型验证','frontier/frontier_zh.md 定理4; frontier/source_newton_results.json'),
('源变量与Perron约束可组合为r(m−1)维非线性方程','已证','需受限冻结局部分支；通用组合实现尚未完成','frontier/frontier_zh.md 定理4B'),
('任意普通低秩因子分解都保留小核心非负性','已否定','带符号规范变换得到负核心元素；正性需非负因子','frontier/frontier_results.json:linear_tests'),
('显式小核心一定比矩阵自由GMRES快','已否定','s60双族2400→80维仍约慢4.75倍','frontier/frontier_results.json:timings'),
('非负因子、负冻结逆非负及ρ(C)<1可保证条件单调Newton','已证','还需下界初值与非负二阶余项，不是所有模型自动满足','frontier/frontier_zh.md 定理5'),
('任意概率可行初值都能安全采用完整Newton步','已否定','合法一态例从x=0一步跳到正数，违反次生成性','frontier/frontier_results.json:counterexamples'),
('足够小的范数型Krylov相对误差保证分量非负','已否定','近零分量可被极小范数误差改变符号','frontier/frontier_results.json:counterexamples'),
('条件下有限个非负Neumann项可保持目标下界','已证','部分和与线性余项均非负；固定项数不保证二次收敛','frontier/frontier_zh.md 定理6'),
('临界三态可给出严格机器精度前向误差证书','严格证书','Fraction区间自映射与压缩，binary64最大元素界≤7.58e-17','frontier/critical_rational_certificate.json; audit/final_certificate_recheck.json'),
('机器精度原残差意味着机器精度前向误差','已否定','100位参考及原标量临界反例同时否定','results/high_precision.json; audit/audit_results.json'),
('任意初值、自动多模态选择并保持概率分支的通用全局Newton','开放','局部正则性、谱根全局括根均不自动给矩阵Newton全局收敛','spectral/theory_zh.md; frontier/frontier_zh.md'),
('一般大规模非PH模型可经济地端到端认证谱根和矩阵前向误差','开放','已完成5个有理小模型证书，尚缺可扩展验证器','frontier/frontier_zh.md; research roadmap')
]
assert len(rows)==40
ledger=[dict(id=f'C{i:02}',claim=a,status=b,qualification=c,evidence=d) for i,(a,b,c,d) in enumerate(rows,1)]
(R/'results/conjecture_ledger.json').write_text(json.dumps(ledger,ensure_ascii=False,indent=2))
lines=['| 编号 | 研究命题 | 结论 | 证明或检验及边界 |','|---|---|---|---|']
for r in ledger:lines.append(f"| {r['id']} | {r['claim']} | {r['status']} | {r['qualification']}；`{r['evidence']}` |")
ledger_md='\n'.join(lines)
counts=Counter(r['status'] for r in ledger)
(R/'Conjecture_Ledger_ZH.md').write_text('# 40 项研究命题与猜想筛选\n\n'+str(dict(counts))+'\n\n'+ledger_md+'\n',encoding='utf-8')

def fmt(v):return f'{v:.3e}'
def qfmt(v):return '0' if v==0 else f'{v:g}'
hp=json.loads((R/'results/high_precision.json').read_text())['cases']
lines=['| q | 普通完整 Newton 真误差 | 流体嵌入真误差 | 谱约束 Newton 真误差 |','|---:|---:|---:|---:|']
for r in sorted(hp,key=lambda x:(x['q']==0,-x['q'])):
 vals=[]
 for m in ['full_newton','fluid_embedding','anchored_newton']:
  v=r['methods'][m];vals.append(fmt(v['forward_error']) if 'forward_error' in v else '失败（保留记录）')
 lines.append('| '+qfmt(r['q'])+' | '+' | '.join(vals)+' |')
precision='\n'.join(lines)
qs=json.loads((R/'results/q_sweep.json').read_text())['cases']
lines=['| q | 完整 Jacobian 条件数 | 谱约束后条件数 | 普通 Newton 更新 | 谱约束 Newton 更新 |','|---:|---:|---:|---:|---:|']
for r in qs:
 if r['q'] not in [1e-2,1e-6,1e-12,1e-20,0.]:continue
 c=r['condition'];a=r['methods']
 lines.append(f"| {qfmt(r['q'])} | {fmt(c['full_condition']) if r['q'] else '奇异（理论）'} | {c['reduced_condition']:.4f} | {a['full_newton']['info']['newton_steps']} | {a['anchored_newton']['info']['newton_steps']} |")
condition='\n'.join(lines)
s=(R/'report/main_template.md').read_text()
s=s.replace('{{PRECISION_TABLE}}',precision).replace('{{CONDITION_TABLE}}',condition).replace('{{LEDGER}}',ledger_md)
s=s.replace('K(a)=Da^2+Ra+C_0+\\sum_a B_a\\phi_a(-a)','K(a)=Da^2+Ra+C_0+\\sum_r B_r\\phi_r(-a)')
s=s.replace('上式中的求和下标与标量参数应区分；下文需要时把分布族下标改为 `r`。选择','选择')
assert '{{' not in s
(R/'MAP_Further_Research_ZH.md').write_text(s,encoding='utf-8')
print(json.dumps({'report_characters':len(s),'conjectures':len(ledger),'statuses':dict(counts)},ensure_ascii=False))
