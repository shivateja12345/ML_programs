
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


df = pd.read_csv("D:\\ML programs\\Student_Performance.csv")
print(df.head())


X = df[['Hours Studied', 'Previous Scores','Sleep Hours','Sample Question Papers Practiced']]
y = df['Performance Index']


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = LinearRegression()
model.fit(X_train, y_train)


y_pred = model.predict(X_test)


mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print(f"Mean Squared Error: {mse:.2f}")
print(f"R² Score: {r2:.2f}")

Hours_Studied = float(input("Enter years of hours studied: "))
Previous_Scores=float(input("Enter previous scores: "))
Sleep_Hours=float(input("Enter sleep hours: "))
Sample_Question=float(input("Enter sample questions practiced: "))


user_input=np.array([[Hours_Studied,Previous_Scores,Sleep_Hours,Sample_Question]])
total_score=model.predict(user_input)  
print(f"\nPredicted Performance Index: {total_score[0]:.2f}")
