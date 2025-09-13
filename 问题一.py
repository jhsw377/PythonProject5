# pip install pandas seaborn matplotlib statsmodels patsy scipy
import pandas as pd
import numpy as np
import statsmodels.api as sm
from patsy import dmatrices
from statsmodels.genmod.generalized_linear_model import SET_USE_BIC_LLF
from scipy.stats import chi2

# 1) 读取与取列（把下面列名改成你文件中的真实中文列名）
df = pd.read_excel("D:\PythonProject5\版本1.2.xlsx")
df = df[['Y染色体浓度', '孕周（天）', '孕妇BMI']].rename(
    columns={'Y染色体浓度': 'V', '孕周（天）': 'GA', '孕妇BMI': 'BMI'}
).dropna()

# 可选：如 GA/BMI 已是Z分数就直接用；若是原始值，可中心化让数值更稳
# df['GA'] = (df['GA'] - df['GA'].mean()) / df['GA'].std()
# df['BMI'] = (df['BMI'] - df['BMI'].mean()) / df['BMI'].std()

# 2) 建模公式（分数Logit：GLM Binomial + Logit，用于0-1比例；V无需Z分数）
# 关系模型：logit(E[V]) = β0 + β1*GA + β2*BMI + β3*GA^2 + β4*BMI^2 + β5*(GA*BMI)
formula_full = 'V ~ GA + BMI + I(GA**2) + I(BMI**2) + GA:BMI'
y, X = dmatrices(formula_full, data=df, return_type='dataframe')

# 3) 拟合（使用稳健标准误HC3）
model = sm.GLM(y, X, family=sm.families.Binomial(link=sm.families.links.Logit()))
res_full = model.fit(cov_type='HC3')

# 4) 信息准则（使用对数似然版BIC）
SET_USE_BIC_LLF(True)
AIC = res_full.aic
BIC_LLF = res_full.bic_llf

# 5) 系数显著性（Wald z 与 p值）
summary_frame = res_full.summary2().tables[1]
# 添加显著性星标
stars = []
for p in summary_frame['P>|z|']:
    if p < 0.001:
        stars.append('***')
    elif p < 0.01:
        stars.append('**')
    elif p < 0.05:
        stars.append('*')
    elif p < 0.1:
        stars.append('·')
    else:
        stars.append('')
summary_frame['Sig'] = stars

# 6) 整体模型显著性（相对于仅截距模型的LR检验）
# GLM提供 null_deviance 与 deviance
if hasattr(res_full, 'null_deviance') and res_full.null_deviance is not None:
    chi2_overall = res_full.null_deviance - res_full.deviance
    df_overall = int(res_full.df_model)
    p_overall = chi2.sf(chi2_overall, df_overall)
else:
    chi2_overall = np.nan
    df_overall = np.nan
    p_overall = np.nan

# 7) 组间Wald检验：非线性项与交互是否联合显著
# 构造约束矩阵，挑选 I(GA ** 2), I(BMI ** 2), GA:BMI 三个参数
param_names = res_full.params.index.tolist()
idx_nonlin = [param_names.index('I(GA ** 2)') if 'I(GA ** 2)' in param_names else -1,
              param_names.index('I(BMI ** 2)') if 'I(BMI ** 2)' in param_names else -1,
              param_names.index('GA:BMI') if 'GA:BMI' in param_names else -1]
idx_nonlin = [i for i in idx_nonlin if i >= 0]
if len(idx_nonlin) > 0:
    R = np.zeros((len(idx_nonlin), len(param_names)))
    for r, j in enumerate(idx_nonlin):
        R[r, j] = 1.0
    wald_res = res_full.wald_test(R)
    chi2_wald = float(wald_res.statistic)
    df_wald = int(wald_res.df_denom if wald_res.df_denom is not None else wald_res.df_num)
    p_wald = float(wald_res.pvalue)
else:
    chi2_wald = np.nan
    df_wald = np.nan
    p_wald = np.nan

# 8) 嵌套LR检验：全模型 vs 仅线性项（GA+BMI）
res_base = sm.GLM.from_formula('V ~ GA + BMI', data=df, family=sm.families.Binomial()).fit()
LR = 2 * (res_full.llf - res_base.llf)
df_diff = int(res_full.df_model - res_base.df_model)
p_lr = chi2.sf(LR, df_diff)

# 9) 输出可直接写入论文的模型公式
coef = res_full.params
# 组装公式字符串
def fmt(x):
    return f"{x:.4f}"

terms = [
    f"{fmt(coef['Intercept'])}",
    f"({fmt(coef['GA'])})·GA",
    f"({fmt(coef['BMI'])})·BMI",
]
if 'I(GA ** 2)' in coef.index:
    terms.append(f"({fmt(coef['I(GA ** 2)'])})·GA^2")
if 'I(BMI ** 2)' in coef.index:
    terms.append(f"({fmt(coef['I(BMI ** 2)'])})·BMI^2")
if 'GA:BMI' in coef.index:
    terms.append(f"({fmt(coef['GA:BMI'])})·(GA×BMI)")
model_formula_print = "logit(E[V]) = " + " + ".join(terms)

# 10) 打印结果
print("\n===== GLM(Binomial-Logit) 拟合结果（重点） =====")
print(model_formula_print)
print(f"AIC = {AIC:.3f}  BIC(LLF) = {BIC_LLF:.3f}")

print("\n[系数显著性：Wald z 与稳健SE(HC3)]")
print(summary_frame[['Coef.', 'Std.Err.', 'z', 'P>|z|', 'Sig']].to_string())

print("\n[整体模型LR检验：相对仅截距]")
print(f"Chi2 = {chi2_overall:.3f}, df = {df_overall}, p = {p_overall:.4g}")

print("\n[联合Wald检验：非线性项与交互项]")
print(f"Chi2 = {chi2_wald:.3f}, df = {df_wald}, p = {p_wald:.4g}")

print("\n[嵌套LR检验：全模型 vs 仅线性(GA+BMI)]")
print(f"LR = {LR:.3f}, df = {df_diff}, p = {p_lr:.4g}")

# 11) 解读提示
print("\n解读建议：\n- 若某系数 p<0.05 视为显著；'Sig'列星标：***<0.001, **<0.01, *<0.05, ·<0.1。\n- 整体LR检验与嵌套LR检验p值<0.05，说明加入的变量/高阶项显著提升拟合。\n- 若联合Wald检验不显著，可考虑去掉二次与交互，报告简化模型。")

