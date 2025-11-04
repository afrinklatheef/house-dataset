


import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the dataset
df = pd.read_csv("/content/boston.csv")

# Check for missing values
print("Missing Values:\n", df.isnull().sum())

# Summary statistics
print("\nSummary Statistics:\n", df.describe())

# Correlation heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
# the annotation would show the correlation values for each pair of variables in your DataFrame.
#annot=True, you're asking the heatmap to display the actual numeric value inside each colored cell.
plt.title("Feature Correlation Heatmap")

plt.show()

# Pairplot for key variables
sns.pairplot(df[['rm', 'lstat', 'ptratio', 'medv']])
plt.show()

# Distribution of target variable (MEDV)
plt.figure(figsize=(8, 5))
sns.histplot(df['medv'], bins=30, kde=True, color='blue')
plt.title("Distribution of House Prices (MEDV)")
plt.xlabel("MEDV")
plt.ylabel("Frequency")
plt.show()



"""train test split"""

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
#define features (x) and target(y)
x = df.drop( columns=['medv'])
y = df['medv']

# split the dataset(80% train, 20% test)
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# train Linear Regression Model
model = LinearRegression()
model.fit(x_train, y_train)

# Make predictions on the test set
y_pred = model.predict(x_test)

# Model Evaluation
rmse = mean_squared_error(y_test, y_pred)** 0.5
r2 = r2_score(y_test, y_pred)

print(f'Rsquare score: {r2:.4F}')
print(f'Root Mean Squared Error(RMSE): {rmse:.4f}')

import matplotlib.pyplot as plt
import seaborn as sns
# scatter plot of actual vs predicted values
plt.figure(figsize=(8, 6))
plt.scatter(x=y_test, y=y_pred, alpha=0.7)
plt.xlabel('Actual prices(medv)')
plt.ylabel('Predicted prices(medv)')
plt.title('Actual vs. Predicted prices(medv)')
plt.axline([0,0],[1,1], color="red",linestyle="--")
plt.show()

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew


# Calculate skewness
skewness = df.skew()

# Plot histograms and boxplots
num_cols = len(df.columns)
plt.figure(figsize=(15, num_cols * 3))

for i, col in enumerate(df.columns):
    plt.subplot(num_cols, 2, 2 * i + 1)
    sns.histplot(df[col], kde=True)
    plt.title(f'Histogram of {col}\nSkewness: {skewness[col]:.2f}')

    plt.subplot(num_cols, 2, 2 * i + 2)
    sns.boxplot(x=df[col])
    plt.title(f'Boxplot of {col}')

plt.tight_layout()
plt.show()

df.skew()

#find highly skewed columns
skewed_cols= df.skew().abs()
highly_skewed= skewed_cols[skewed_cols>1].index
negatively_skewed= skewed_cols[skewed_cols<1].index
print("highly_skewed_cols:\n",highly_skewed)
print("negatively_skewed:\n",negatively_skewed)

import numpy as np
df[highly_skewed]=df[highly_skewed].apply(lambda x: np.log1p(x))
df[highly_skewed]

from sklearn.preprocessing import PowerTransformer
pt=PowerTransformer(method='yeo-johnson')
df[negatively_skewed]=pt.fit_transform(df[negatively_skewed])
df[negatively_skewed]

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
#define features (x) and target(y)
x = df.drop( columns=['medv'])
y = df['medv']

# split the dataset(80% train, 20% test)
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

# train Linear Regression Model
model = LinearRegression()
model.fit(x_train, y_train)

# Make predictions on the test set
y_pred = model.predict(x_test)

# Model Evaluation
rmse = mean_squared_error(y_test, y_pred)** 0.5
r2 = r2_score(y_test, y_pred)

print(f'Rsquare score: {r2:.4F}')
print(f'Root Mean Squared Error(RMSE): {rmse:.4f}')

# Define feature values manually
input_data = {
    "crim":float(input("Enter crime rate: ")),
    "zn":float(input("Enter proportion of residential land zoned for lots over 25,000 sq.ft: ")),
    "indus":float(input("Enter proportion of non-retail business acres per town: ")),
    "chas":float(input("Enter Charles River dummy variable (= 1 if tract bounds river; 0 otherwise): ")),
    "nox":float(input("Enter nitrogen oxides concentration (parts per 10 million): ")),
    "rm":float(input("Enter average number of rooms per dwelling: ")),
    "age":float(input("Enter proportion of owner-occupied units built prior to 1940: ")),
    "dis":float(input("Enter weighted mean of distances to five Boston employment centres: ")),
    "rad":float(input("Enter index of accessibility to radial highways: ")),
    "tax":float(input("Enter full-value property-tax rate per $10,000: ")),
    "ptratio":float(input("Enter pupil-teacher ratio by town: ")),
    "b":float(input("Enter 1000(Bk - 0.63)^2 where Bk is the proportion of blacks by town: ")),
    "lstat":float(input("Enter lower status of the population (percent): "))
}

# Convert to DataFrame
import pandas as pd
input_df = pd.DataFrame([input_data])

#prediction house price
predicted_price = model.predict(input_df)[0]
print(f"Predicted House Price(MEDV): {predicted_price:.2f}")

import matplotlib.pyplot as plt
import seaborn as sns
# scatter plot of actual vs predicted values
plt.figure(figsize=(8, 6))
plt.scatter(x=y_test, y=y_pred, alpha=0.7)
plt.xlabel('Actual prices(medv)')
plt.ylabel('Predicted prices(medv)')
plt.title('Actual vs. Predicted prices(medv)')
plt.axline([0,0],[1,1], color="red",linestyle="--")
plt.show()

from sklearn.preprocessing import PolynomialFeatures

#Apply polynoialFeatures (degree=2)
poly=PolynomialFeatures(degree=2, include_bias=False)
x_poly=poly.fit_transform(x)


# split the dataset(80% train, 20% test)
x_train, x_test, y_train, y_test = train_test_split(x_poly, y, test_size=0.2, random_state=42)

# train Linear Regression Model
model = LinearRegression()
model.fit(x_train, y_train)

# Make predictions on the test set
y_pred = model.predict(x_test)

# Model Evaluation
rmse = mean_squared_error(y_test, y_pred)** 0.5
r2 = r2_score(y_test, y_pred)

print(f'Rsquare score: {r2:.4F}')
print(f'Root Mean Squared Error(RMSE): {rmse:.4f}')

import matplotlib.pyplot as plt
import seaborn as sns
# scatter plot of actual vs predicted values
plt.figure(figsize=(8, 6))
plt.scatter(x=y_test, y=y_pred, alpha=0.7)
plt.xlabel('Actual prices(medv)')
plt.ylabel('Predicted prices(medv)')
plt.title('Actual vs. Predicted prices(medv)')
plt.axline([0,0],[1,1], color="red",linestyle="--")
plt.show()

"""ensemble model
both regression and classification
(if it is small data set or high ,,has high performance)

"""

from sklearn.ensemble import RandomForestRegressor

#Train Random Forest
from sklearn.ensemble import RandomForestRegressor

#Train Random Forest
rf_model=RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(x_train, y_train)

# Make predictions on the test set
y_pred = rf_model.predict(x_test)
r2=r2_score(y_test, y_pred)
rmse=mean_squared_error(y_test, y_pred)** 0.5

print("R2 Score:", r2)
print("RMSE:", rmse)

import matplotlib.pyplot as plt
import seaborn as sns
# scatter plot of actual vs predicted values
plt.figure(figsize=(8, 6))
plt.scatter(x=y_test, y=y_pred, alpha=0.7)
plt.xlabel('Actual prices(medv)')
plt.ylabel('Predicted prices(medv)')
plt.title('Actual vs. Predicted prices(medv)')
plt.axline([0,0],[1,1], color="red",linestyle="--")
plt.show()

"""random forest

various classification algorithms

logistic regression(model)

support vector machines

k-nearest neighbours(K_NN)

naive baves
"""

