import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------
# 1. Load Dataset
# ---------------------------------------------------
data = pd.read_csv(r"D:\ML programs\energy_consumption22.csv")

print("\n===== RAW DATA HEAD =====")
print(data.head())

# ---------------------------------------------------
# 2. Remove Duplicates
# ---------------------------------------------------
data.drop_duplicates(inplace=True)

# ---------------------------------------------------
# 3. Handle Missing Values
# ---------------------------------------------------
num_cols = data.select_dtypes(include=['int64', 'float64']).columns
data[num_cols] = data[num_cols].fillna(data[num_cols].median())

# ---------------------------------------------------
# 4. Outlier Removal using IQR
# ---------------------------------------------------
def remove_outliers_iqr(df, column):
    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_limit = Q1 - 1.5 * IQR
    upper_limit = Q3 + 1.5 * IQR
    return df[(df[column] >= lower_limit) & (df[column] <= upper_limit)]

data = remove_outliers_iqr(data, 'occupants')
data = remove_outliers_iqr(data, 'energy_cost_brl')

# ---------------------------------------------------
# 5. Feature Scaling (Optional)
# ---------------------------------------------------
scaler = StandardScaler()
data['occupants_scaled'] = scaler.fit_transform(data[['occupants']])

# ---------------------------------------------------
# 6. Prepare Features & Labels
# ---------------------------------------------------
X = data[['occupants']]       # original or you can use ['occupants_scaled']
y = data['energy_cost_brl']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------------------------------
# 7. Train Linear Regression Model
# ---------------------------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# ---------------------------------------------------
# 8. Evaluate the Model
# ---------------------------------------------------
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\nMean Squared Error: {mse:.2f}")
print(f"R² Score: {r2:.2f}")

# ---------------------------------------------------
# 9. Plot Regression Line
# ---------------------------------------------------
plt.scatter(X, y, label='Actual Data')
plt.plot(X, model.predict(X), label='Regression Line')

plt.xlabel('Number of Occupants')
plt.ylabel('Energy Cost (BRL)')
plt.title('Energy Cost vs Occupants (Linear Regression)')
plt.legend()
plt.show()

# ---------------------------------------------------
# 10. User Prediction
# ---------------------------------------------------
occupants = float(input("Enter number of occupants: "))
user_input = np.array([[occupants]])

predicted_cost = model.predict(user_input)

print(f"\nPredicted Energy Cost for {occupants} occupants: {predicted_cost[0]:.2f}")
