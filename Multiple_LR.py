from sklearn.datasets import load_diabetes

X, y = load_diabetes(return_X_y=True)

from sklearn.model_selection import train_test_split

X_train, X_test , y_train, y_test = train_test_split(X,y, test_size= 0.3, random_state=2)

print(X_train.shape)

from sklearn.linear_model import LinearRegression

lr = LinearRegression()

lr.fit(X_train, y_train)

from sklearn.metrics import r2_score

y_pred = lr.predict(X_test)

print(r2_score(y_test,y_pred))

print(lr.coef_)

print(lr.intercept_)

