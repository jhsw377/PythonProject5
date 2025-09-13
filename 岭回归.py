from sklearn import linear_model
from sklearn.linear_model import Ridge

reg = linear_model.Ridge (alpha = .5)
reg.fit ([[0, 0], [0, 0], [1, 1]], [0, .1, 1])
Ridge(alpha=0.5, copy_X=True, fit_intercept=True, max_iter=None,
  random_state=None, solver='auto', tol=0.001)
print(reg.coef_)#斜率
print(reg.intercept_)#截距
