# Multiple Linear Regression

This project implements **Multiple Linear Regression** in two different ways:

1. **From Scratch using NumPy**
2. **Using Scikit-learn**

The project uses the built-in **Diabetes dataset** from Scikit-learn and evaluates the model using the **R² (R-squared) score**.

---

## 📌 What is Multiple Linear Regression?

Multiple Linear Regression is used when we have **multiple independent variables (features)** to predict one dependent variable.

The equation is:

$$
\hat{y} = \beta_0 + \beta_1X_1 + \beta_2X_2 + \cdots + \beta_nX_n
$$

Where:

* $\hat{y}$ = predicted value
* $\beta_0$ = intercept
* $\beta_1, \beta_2, ..., \beta_n$ = coefficients
* $X_1, X_2, ..., X_n$ = input features

For this project, the coefficients are calculated using the **Ordinary Least Squares (OLS)** equation:

$$
\beta = (X^TX)^{-1}X^Ty
$$

---

## 📊 Dataset

The project uses the **Diabetes dataset** provided by Scikit-learn.

```python
from sklearn.datasets import load_diabetes

X, y = load_diabetes(return_X_y=True)
```

* `X` contains the input features.
* `y` contains the target values.
* The dataset contains multiple features, so it is suitable for Multiple Linear Regression.

---

# 1. Multiple Linear Regression From Scratch

The first implementation creates a custom regression class called `MeraLR`.

### Import Libraries

```python
from sklearn.datasets import load_diabetes
import numpy as np
from sklearn.metrics import r2_score
```

We use:

* `load_diabetes` → loads the dataset
* `numpy` → performs matrix operations
* `r2_score` → evaluates model performance

---

## Train-Test Split

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.3,
    random_state=2
)
```

The dataset is divided into:

* **70% training data**
* **30% testing data**

`random_state=2` ensures that the same split is created every time.

---

## Creating the Custom Model

```python
class MeraLR:

    def __init__(self):
        self.coeff_ = None
        self.intercept_ = None
```

Two variables are created:

### `coeff_`

Stores the coefficients:

```text
β₁, β₂, β₃, ..., βₙ
```

### `intercept_`

Stores:

```text
β₀
```

So the final model becomes:

$$
\hat{y} = \beta_0 + \beta_1X_1 + \beta_2X_2 + ... + \beta_nX_n
$$

---

# 2. Training the Model

The `fit()` method calculates the coefficients.

```python
def fit(self, X_train, y_train):

    X_train = np.insert(
        X_train,
        0,
        1,
        axis=1
    )

    betas = np.linalg.inv(
        np.dot(X_train.T, X_train)
    ).dot(
        X_train.T
    ).dot(y_train)

    self.intercept_ = betas[0]
    self.coeff_ = betas[1:]
```

### Adding the Intercept Column

```python
X_train = np.insert(X_train, 0, 1, axis=1)
```

A column of `1`s is added to the beginning of the feature matrix.

For example:

```text
Original X:

X1   X2   X3
10   20   30
15   25   35
```

After adding the intercept column:

```text
1   X1   X2   X3
1   10   20   30
1   15   25   35
```

This allows the intercept $\beta_0$ to be calculated using the same matrix equation.

---

## Calculating Beta Values

```python
betas = np.linalg.inv(
    np.dot(X_train.T, X_train)
).dot(
    X_train.T
).dot(y_train)
```

This is the NumPy implementation of:

$$
\beta = (X^TX)^{-1}X^Ty
$$

The resulting `betas` contains:

```text
[β₀, β₁, β₂, β₃, ..., βₙ]
```

Then:

```python
self.intercept_ = betas[0]
```

stores $\beta_0$.

And:

```python
self.coeff_ = betas[1:]
```

stores:

```text
β₁, β₂, β₃, ..., βₙ
```

---

# 3. Making Predictions

The `predict()` method is:

```python
def predict(self, X_test):

    y_pred = np.dot(X_test, self.coeff_) + self.intercept_

    return y_pred
```

This implements the Multiple Linear Regression equation:

$$
\hat{y} = X\beta + \beta_0
$$

In simple terms:

```text
Prediction =
(feature × coefficient)
+ (feature × coefficient)
+ ...
+ intercept
```

---

# 4. Training and Prediction

Create the model:

```python
lr = MeraLR()
```

Train it:

```python
lr.fit(X_train, y_train)
```

View the coefficients:

```python
print(lr.coeff_)
```

View the intercept:

```python
print(lr.intercept_)
```

Make predictions:

```python
y_pred = lr.predict(X_test)
```

---

# 5. Model Evaluation

The model is evaluated using the **R² score**.

```python
print(r2_score(y_test, y_pred))
```

R² tells us how well the model explains the variation in the target variable.

### R² interpretation

```text
R² = 1       → Perfect prediction
R² = 0       → Model explains none of the variation
R² < 0       → Model performs worse than a basic mean prediction
```

---

# 6. Multiple Linear Regression Using Scikit-learn

The second implementation uses Scikit-learn's built-in `LinearRegression` class.

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

lr = LinearRegression()

lr.fit(X_train, y_train)

print(lr.coef_)
print(lr.intercept_)

y_pred = lr.predict(X_test)

print(r2_score(y_test, y_pred))
```

Scikit-learn performs the regression calculations internally.

---

# 🔄 From Scratch vs Scikit-learn

| From Scratch                       | Scikit-learn                  |
| ---------------------------------- | ----------------------------- |
| Custom `MeraLR` class              | `LinearRegression()`          |
| NumPy matrix calculations          | Library handles calculations  |
| Uses OLS formula directly          | OLS implementation internally |
| Good for understanding mathematics | Good for real-world projects  |
| More code                          | Less code                     |

---

# 🧠 What This Project Demonstrates

This project helps understand the complete flow of Multiple Linear Regression:

```text
Load Dataset
      ↓
Train-Test Split
      ↓
Create Model
      ↓
Calculate Coefficients
      ↓
Calculate Intercept
      ↓
Make Predictions
      ↓
Evaluate Using R²
```

The main mathematical concept implemented from scratch is:

$$
\boxed{\beta = (X^TX)^{-1}X^Ty}
$$

And the final prediction is:

$$
\boxed{\hat{y} = \beta_0 + \beta_1X_1 + \beta_2X_2 + \cdots + \beta_nX_n}
$$

---



## Goal

The goal of this project is to understand **how Multiple Linear Regression works mathematically and how the same model can be implemented using Scikit-learn**.
