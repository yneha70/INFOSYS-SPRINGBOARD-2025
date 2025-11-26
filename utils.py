from werkzeug.security import generate_password_hash, check_password_hash
import random, string, pickle
import numpy as np
from datetime import datetime, timedelta

FEATURE_ORDER = ['age','sex','cp','trestbps','chol','fbs','restecg',
                 'thalach','exang','oldpeak','slope','ca','thal']


def hash_password(password: str) -> str:
    """Hash a password using werkzeug.security"""
    return generate_password_hash(password)

def check_password(input_password: str, stored_hash: str) -> bool:
    """Check if the input password matches the stored hash"""
    return check_password_hash(stored_hash, input_password)


def generate_otp(length=6) -> str:
    """Generate a numeric OTP"""
    return ''.join(random.choices(string.digits, k=length))

def otp_expires_in(minutes=10) -> datetime:
    """Return expiry datetime for OTP"""
    return datetime.utcnow() + timedelta(minutes=minutes)


def load_model_and_scaler(model_path: str, scaler_path: str):
    """Load ML model and scaler from disk"""
    try:
        with open(model_path, "rb") as f:
            model = pickle.load(f)
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)
        return model, scaler
    except Exception as e:
        print("Error loading model/scaler:", e)
        return None, None

def prepare_features_from_dict(data: dict, scaler=None):
    """Prepare numpy array for ML prediction"""
    arr = [data.get(f, 0) for f in FEATURE_ORDER]
    arr = np.array(arr).reshape(1, -1)
    if scaler:
        arr = scaler.transform(arr)
    return arr
