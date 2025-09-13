# 数据归一化（按行：即样本）
from sklearn.preprocessing import normalize
import numpy as np

# 创建一个numpy数组
X = np.array([[1., -1., 2.],
              [2., 0., 0.],
              [0., 1., -1.]])

# 对数据进行归一化处理，使用默认的L2范数
X_normalized = normalize(X, norm='l2')
print(X_normalized)