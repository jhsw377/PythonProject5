import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from skopt import gp_minimize
from skopt.space import Real, Integer

# 数据输入
data = pd.read_csv('附件 -1.2.1.csv')
BMI = data['孕妇BMI'].values
GA = data['孕周（天）'].values
Y = data['Y染色体浓度'].values

# GLM模型系数
coef = {
    'intercept': -2.4885,
    'GA': 0.0579,
    'BMI': -0.0750,
    'GA2': 0.0241,
    'BMI2': -0.0269,
    'GA_BMI': 0.0265
}

# 新风险函数：基于蒙特卡洛模拟
def risk_func(params, n_simulations=1000):
    bmi_low, bmi_high, t = params
    
    # 无效参数检查
    if bmi_low >= bmi_high:
        return 1.0  # 无效区间，返回最大风险
    
    # 将孕周转换为天数
    t_days = t * 7
    
    # 在BMI区间内生成随机样本
    bmi_samples = np.random.uniform(bmi_low, bmi_high, n_simulations)
    
    # 计算线性预测值
    linear_pred = (
        coef['intercept'] +
        coef['GA'] * t_days +
        coef['BMI'] * bmi_samples +
        coef['GA2'] * (t_days**2) +
        coef['BMI2'] * (bmi_samples**2) +
        coef['GA_BMI'] * (t_days * bmi_samples)
    )
    
    # 计算概率 (logit逆函数)
    probabilities = 1 / (1 + np.exp(-linear_pred))
    
    # 计算风险：预测浓度<4的概率
    risk = np.mean(probabilities)
    
    return risk

# 参数空间
space = [Real(20, 50, name='bmi_low'), 
         Real(20, 50, name='bmi_high'), 
         Integer(10, 25, name='t')]

# 模型调用：贝叶斯优化
res = gp_minimize(lambda params: risk_func(params, n_simulations=1000), 
                  space, n_calls=30, random_state=0)

bmi_low_opt, bmi_high_opt, t_opt = res.x
print(f"最优BMI分组: [{bmi_low_opt:.1f}, {bmi_high_opt:.1f}), 最优检测时点: {t_opt}周, 最小风险: {res.fun:.3f}")

# 结果输出与可视化
plt.figure(figsize=(7,4))
plt.bar(['方案风险'], [res.fun], color='skyblue')
plt.ylabel('风险值')
plt.title('最优分组与时点下的风险')
plt.tight_layout()
plt.show()