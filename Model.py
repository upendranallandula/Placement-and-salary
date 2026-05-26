import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

#load the dataset
df = pd.read_csv('Placement salary.csv')

X = df[['technical_skills','experience_score','salary_per_month','soft_skills','skill_academic_ratio']]
y = df['placed']
X = pd.get_dummies(X, drop_first=True)

#Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

#train a model
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

#prediction
y_pred=model.predict(X_test)

#testing accuracy
print("Accuracy:", accuracy_score(y_test, y_pred))

#predict RMSE,R2
from sklearn.metrics import r2_score, mean_squared_error

y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("R²:", r2)
print("RMSE:", rmse)