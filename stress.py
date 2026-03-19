import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("StressLevelDataset.csv")
print(df.head())
print(df.shape)
print(df.columns.tolist())
print(df.isnull().sum())  

# Convert stress_level to 0-100 scale
df['stress_score'] = (df['stress_level'] / df['stress_level'].max()) * 100
print(df['stress_score'].head(10))

# X = all columns except stress_level and stress_score
X = df.drop(columns=['stress_level', 'stress_score'])

# y = the stress score we want to predict
y = df['stress_score']

print("Features shape:", X.shape)
print("Target shape:", y.shape)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

from sklearn.ensemble import RandomForestRegressor

# Create the model
model = RandomForestRegressor(n_estimators=100, random_state=42)

# Train the model
model.fit(X_train, y_train)

print("Model training complete!")

from sklearn.metrics import mean_absolute_error, r2_score

# Make predictions on test data
y_pred = model.predict(X_test)

# Check accuracy
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Mean Absolute Error:", round(mae, 2))
print("R2 Score:", round(r2, 2))

# Predict stress for a new student
new_student = pd.DataFrame([{
    'anxiety_level': 10,
    'self_esteem': 14,
    'mental_health_history': 0,
    'depression': 11,
    'headache': 20,
    'blood_pressure': 1,
    'sleep_quality': 2,
    'breathing_problem': 15,
    'noise_level': 2,
    'living_conditions': 2,
    'safety': 2,
    'basic_needs': 2,
    'academic_performance': 51,
    'study_load': 2,
    'teacher_student_relationship': 100,
    'future_career_concerns': 100,
    'social_support': 2,
    'peer_pressure': 3,
    'extracurricular_activities': 3,
    'bullying': 2
}])

prediction = model.predict(new_student)
print("Predicted Stress Score:", round(prediction[0], 1), "/ 100")