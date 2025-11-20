import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

# Дані з попереднього завдання (варіант 2)
m = 100
X = 6 * np.random.rand(m, 1) - 3
y = 0.6 * X**2 + X + 2 + np.random.randn(m, 1)

def plot_learning_curves(model, X, y):
    train_errors, val_errors = [], []
    for m in range(2, len(X)):
        model.fit(X[:m], y[:m])
        ytrain_pred = model.predict(X[:m])
        yval_pred = model.predict(X)
        train_errors.append(mean_squared_error(y[:m], ytrain_pred))
        val_errors.append(mean_squared_error(y, yval_pred))

    plt.plot(train_errors, "r-+", linewidth=2)
    plt.plot(val_errors, "b-", linewidth=2)
    plt.show()

# Лінійна модель
lin_reg = LinearRegression()
plot_learning_curves(lin_reg, X, y)

# Поліноміальна 10-го ступеня
poly = PolynomialFeatures(degree=10, include_bias=False)
X_poly = poly.fit_transform(X)
lin_reg_poly = LinearRegression()
plot_learning_curves(lin_reg_poly, X_poly, y)

# Поліноміальна 2-го ступеня
poly2 = PolynomialFeatures(degree=2, include_bias=False)
X_poly2 = poly2.fit_transform(X)
lin_reg_poly2 = LinearRegression()
plot_learning_curves(lin_reg_poly2, X_poly2, y)
