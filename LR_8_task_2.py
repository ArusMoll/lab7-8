import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression

# ВАРІАНТ 2
m = 100
X = 6 * np.random.rand(m, 1) - 3
y = 0.6 * X**2 + X + 2 + np.random.randn(m, 1)

# Лінійна регресія
lin_reg = LinearRegression()
lin_reg.fit(X, y)
y_lin = lin_reg.predict(X)

# Поліноміальна регресія
poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X)

lin_reg2 = LinearRegression()
lin_reg2.fit(X_poly, y)
y_poly = lin_reg2.predict(X_poly)

# Графік
plt.scatter(X, y, color='blue')
plt.plot(X, y_lin, color='red')
plt.plot(X, y_poly, color='green')
plt.show()

print("Linear model:", lin_reg.intercept_, lin_reg.coef_)
print("Poly model:", lin_reg2.intercept_, lin_reg2.coef_)
