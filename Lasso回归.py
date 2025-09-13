from sklearn import linear_model
from sklearn.linear_model import Lasso

reg = linear_model.Lasso(alpha = 0.1)
reg.fit([[0, 0], [1, 1]], [0, 1])
print(reg.coef_)
print(reg.intercept_)
Lasso(alpha=0.1, copy_X=True, fit_intercept=True, max_iter=1000,
  positive=False, precompute=False, random_state=None,
 selection='cyclic', tol=0.0001, warm_start=False)
print(reg.predict([[1, 1]]))
