import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score


# STEP 1: Load the Dataset

df = pd.read_csv(r"D:\ML programs\Salary_dataset.csv")

print("\nDataset Preview:")
print(df.head())


# STEP 2: Feature (X) and Target (y) Selection

X = df[['YearsExperience']]   # independent variables
y = df['Salary']                  # dependent variable


# STEP 3: Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# STEP 4: Feature Scaling

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# STEP 5: Ridge Regression Model

ridge = Ridge(alpha=10)  # You can change alpha if needed (0.1, 1, 5, 10, 20)


# STEP 6: Train the Model

ridge.fit(X_train_scaled, y_train)


# STEP 7: Predict on Test Data

y_pred = ridge.predict(X_test_scaled)


# STEP 8: Evaluate the Model

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n--- Ridge Regression Results ---")
print("Coefficients:", ridge.coef_)
print("Intercept:", ridge.intercept_)
print("Mean Squared Error:", mse)
print("R² Score:", r2)


# STEP 9: Predict New Data

new_data = [[3]]   # Example: 1800 m² building, 3 occupants
new_data_scaled = scaler.transform(new_data)
new_prediction = ridge.predict(new_data_scaled)

print("\nPredicted Energy Cost for New Data:", new_prediction[0])
