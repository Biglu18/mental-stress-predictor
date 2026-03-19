import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib

# Load data
df = pd.read_csv("StressLevelDataset.csv")
df['stress_score'] = (df['stress_level'] / df['stress_level'].max()) * 100

# Features and target
X = df.drop(columns=['stress_level', 'stress_score'])
y = df['stress_score']

# Train
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save the model
joblib.dump(model, 'stress_model.pkl')
print("Model saved successfully!")