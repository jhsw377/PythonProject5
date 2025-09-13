import pandas as pd
import numpy as np

# 读取数据
df = pd.read_csv('版本1.3.csv', encoding='utf-8')

# 处理Y染色体浓度列
df['Y染色体浓度_二值化'] = (df['Y染色体浓度'] >= 0.04).astype(int)

# 查看处理结果
print("Y染色体浓度二值化结果:")
print(f"原始数据范围: {df['Y染色体浓度'].min():.4f} - {df['Y染色体浓度'].max():.4f}")
print(f"二值化后: 0的个数 = {(df['Y染色体浓度_二值化'] == 0).sum()}, 1的个数 = {(df['Y染色体浓度_二值化'] == 1).sum()}")
print(f"达标比例: {df['Y染色体浓度_二值化'].mean():.3f}")

# 显示前几行对比
print("\n前10行对比:")
print(df[['Y染色体浓度', 'Y染色体浓度_二值化']].head(10))

# 保存处理后的数据
df.to_csv('版本1.3_处理后.csv', index=False, encoding='utf-8')
print("\n处理后的数据已保存为 '版本1.3_处理后.csv'")