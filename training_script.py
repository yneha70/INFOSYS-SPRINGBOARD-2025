import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# ------------------------
# 1. Load dataset
# ------------------------
df = pd.read_csv("dataset/heart.csv")  

# Features and target
X = df.drop("target", axis=1)   # target column = heart disease presence
y = df["target"]

# ------------------------
# 2. Split data
# ------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ------------------------
# 3. Scale features
# ------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ------------------------
# 4. Train model
# ------------------------
model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

# ------------------------
# 5. Evaluate
# ------------------------
y_pred = model.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
print(f"✅ Model trained with accuracy: {acc:.2f}")

# ------------------------
# 6. Save model & scaler
# ------------------------
os.makedirs("models", exist_ok=True)

with open("models/heart_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("✅ Model and Scaler saved successfully in /models/")
