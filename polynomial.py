import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score   # <-- Added import

# Load dataset
df = pd.read_csv(r"D:\ML programs\Ice_cream selling data.csv")

# Clean column names
df.columns = df.columns.str.strip()     # remove spaces in the column names
print("Columns in dataset:", df.columns)

# Separate features and target
X = df[['Temperature (°C)']]
y = df['Ice Cream Sales (units)']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Polynomial features (degree 2)
poly = PolynomialFeatures(degree=2)
X_poly_train = poly.fit_transform(X_train)
X_poly_test = poly.transform(X_test)

# Train model
model = LinearRegression()
model.fit(X_poly_train, y_train)

# Predict on test set
y_pred = model.predict(X_poly_test)

print("Mean Squared Error:", mean_squared_error(y_test, y_pred))   
print("R2 Score:", r2_score(y_test, y_pred))                      

# Visualize Polynomial Regression
plt.scatter(X, y, color='blue')
X_grid = np.arange(min(X['Temperature (°C)']), max(X['Temperature (°C)']), 0.1).reshape(-1,1)
y_grid_pred = model.predict(poly.transform(X_grid))
plt.plot(X_grid, y_grid_pred, color='red')
plt.xlabel('Temperature (°C)')
plt.ylabel('Ice Cream Sales (units)')
plt.title('Polynomial Regression: Ice Cream Sales vs Temperature')
plt.show()

# Predict for user input
temperature = float(input("Enter temperature: "))
user_input = np.array([[temperature]])
user_input_poly = poly.transform(user_input)
predicted_sales = model.predict(user_input_poly)
print(f"Predicted sales for {temperature}°C: {predicted_sales[0]:.2f}")
