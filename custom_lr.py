from sklearn.datasets import load_diabetes
import numpy as np
from sklearn.metrics import r2_score
X, y = load_diabetes(return_X_y=True)

from sklearn.model_selection import train_test_split

X_train, X_test , y_train, y_test = train_test_split(X,y, test_size= 0.3, random_state=2)

class MeraLR:
    def __init__(self):
        self.coeff_ = None
        self.intercept_ = None


    def fit(self, X_train, y_train):
        X_train = np.insert(X_train,0,1,axis =1)
        betas = np.linalg.inv(np.dot(X_train.T,X_train)).dot(X_train.T).dot(y_train)
        self.intercept_ = betas[0]
        self.coeff_ = betas[1:]


    def predict(self,X_test):
        y_pred = np.dot(X_test, self.coeff_) + self.intercept_
        return y_pred


lr = MeraLR()

lr.fit(X_train, y_train)

print(lr.coeff_)
print(lr.intercept_)

y_pred = lr.predict(X_test)

print(r2_score(y_test, y_pred))