# Polynomial Regression Example

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Example Dataset (Years of Experience vs Salary)
data = {
    'Experience': [1, 2, 3, 4, 5, 6, 7, 8],
    'Salary': [35000, 39000, 42000, 46000, 51000, 60000, 68000, 78000]
}

df = pd.DataFrame(data)

# Step 1: Choose Input (X) and Output (Y)
X = df[['Experience']]
Y = df['Salary']

# Step 2: Split data into train & test
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=1)

# Step 3: Convert X to Polynomial Features (degree = 2)
poly = PolynomialFeatures(degree=2)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)

# Step 4: Train model
model = LinearRegression()
model.fit(X_train_poly, Y_train)

# Step 5: Predict
Y_pred = model.predict(X_test_poly)

# Step 6: Evaluation
print("Mean Squared Error:", mean_squared_error(Y_test, Y_pred))
print("R2 Score:", r2_score(Y_test, Y_pred))

# Predict for new input
years = float(input("Enter years of experience: "))
new_data = np.array([[years]])
new_data_poly = poly.transform(new_data)
predicted_salary = model.predict(new_data_poly)
print("Predicted Salary:", predicted_salary[0])
