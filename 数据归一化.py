# 数据归一化（按列：即特征）


from sklearn.preprocessing import MinMaxScaler
import numpy as np
from sklearn.model_selection import train_test_split
X = np.arange(30).reshape(5, 6)

X_train, X_test = train_test_split(X,test_size=0.2,random_state=42)
print(X_train)
print(X_test)
scaler = MinMaxScaler()
X_train_normalized = scaler.fit_transform(X_train)
X_test_normalized = scaler.transform(X_test)

print(X_test_normalized)
print(X_train_normalized)
