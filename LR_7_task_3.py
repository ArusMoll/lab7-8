import numpy as np
from sklearn import linear_model
import sklearn.metrics as sm
from sklearn.preprocessing import PolynomialFeatures

# Дані
input_file = 'data_multivar_regr.txt'
data = np.loadtxt(input_file, delimiter=',')
X, y = data[:, :-1], data[:, -1]

num_training = int(0.8 * len(X))
X_train, y_train = X[:num_training], y[:num_training]
X_test, y_test = X[num_training:], y[num_training:]

# Лінійна регресія
linear_regressor = linear_model.LinearRegression()
linear_regressor.fit(X_train, y_train)
y_pred_linear = linear_regressor.predict(X_test)

print("Linear Regressor performance:")
print("MAE =", sm.mean_absolute_error(y_test, y_pred_linear))
print("MSE =", sm.mean_squared_error(y_test, y_pred_linear))
print("MedianAE =", sm.median_absolute_error(y_test, y_pred_linear))
print("Variance =", sm.explained_variance_score(y_test, y_pred_linear))
print("R2 =", sm.r2_score(y_test, y_pred_linear))

# Поліноміальний регресор
polynomial = PolynomialFeatures(degree=10)
X_train_poly = polynomial.fit_transform(X_train)

poly_model = linear_model.LinearRegression()
poly_model.fit(X_train_poly, y_train)

datapoint = [[7.75, 6.35, 5.56]]
poly_dp = polynomial.fit_transform(datapoint)

print("\nLinear regression prediction:", linear_regressor.predict(datapoint))
print("Polynomial regression prediction:", poly_model.predict(poly_dp))
