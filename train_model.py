# train_model.py
import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from utils import FEATURE_ORDER

DATA_PATH = os.path.join("data", "heart.csv")
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "heart_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

os.makedirs(MODEL_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH)

if 'target' not in df.columns:
    for candidate in ['HeartDisease', 'hd', 'diagnosis', 'target']:
        if candidate in df.columns:
            df = df.rename(columns={candidate: 'target'})
            break
    else:
        raise RuntimeError("No target column found in CSV. Rename the label to 'target'.")

X = df[FEATURE_ORDER]
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = LogisticRegression(max_iter=1000)
model.fit(X_train_scaled, y_train)

joblib.dump(model, MODEL_PATH)
joblib.dump(scaler, SCALER_PATH)

print("Saved model to", MODEL_PATH)
