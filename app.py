import os
import json
from flask import Flask, request, jsonify, render_template, session, redirect, url_for
from flask_cors import CORS
from werkzeug.utils import secure_filename
from models import db, User, Prediction
from utils import hash_password, check_password
import joblib
import pandas as pd

def create_app():
    app = Flask(
        __name__,
        template_folder=os.path.join(os.path.dirname(__file__), "templates"),
        static_folder=os.path.join(os.path.dirname(__file__), "static")
    )
    app.config['SECRET_KEY'] = "dev-secret-key"
    app.config['SQLALCHEMY_DATABASE_URI'] = "sqlite:///" + os.path.join(app.instance_path, "heart_app.db")
    app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
    app.config['UPLOAD_FOLDER'] = os.path.join(app.instance_path, "uploads")
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

    db.init_app(app)
    CORS(app, supports_credentials=True)

    BASE_DIR = os.path.dirname(__file__)
    MODEL_PATH = os.path.join(BASE_DIR, "../models/heart_model.pkl")
    SCALER_PATH = os.path.join(BASE_DIR, "../models/scaler.pkl")
    LABEL_ENCODERS_PATH = os.path.join(BASE_DIR, "../models/label_encoders.pkl")
    NUM_IMPUTER_PATH = os.path.join(BASE_DIR, "../models/num_imputer.pkl")
    CAT_IMPUTER_PATH = os.path.join(BASE_DIR, "../models/cat_imputer.pkl")

    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        label_encoders = joblib.load(LABEL_ENCODERS_PATH)
        num_imputer = joblib.load(NUM_IMPUTER_PATH)
        cat_imputer = joblib.load(CAT_IMPUTER_PATH)
        print("✅ Model, scaler, encoders, and imputers loaded successfully!")
    except Exception as e:
        raise RuntimeError(f"❌ Error loading model/scaler/encoders/imputers: {e}")

    def preprocess_input(data_dict):
        df = pd.DataFrame([data_dict])
        categorical_cols = [
            'sex', 'chest_pain_type', 'rest_ecg',
            'exercise_induced_angina', 'slope',
            'thalassemia', 'vessels_colored_by_flourosopy'
        ]
        numeric_cols = df.drop(columns=categorical_cols, errors='ignore').columns

        df[numeric_cols] = num_imputer.transform(df[numeric_cols])
        df[categorical_cols] = cat_imputer.transform(df[categorical_cols])

        for col in categorical_cols:
            if col in df.columns:
                valid_classes = label_encoders[col].classes_
                df[col] = df[col].apply(lambda x: x if x in valid_classes else valid_classes[0])
                df[col] = label_encoders[col].transform(df[col])

        return scaler.transform(df)

    with app.app_context():
        db.create_all()

    @app.route("/")
    @app.route("/login")
    def login_page():
        return render_template("login.html")

    @app.route("/signup")
    def signup_page():
        return render_template("signup.html")

    @app.route("/home")
    def home():
        if 'user_id' not in session:
            return redirect(url_for('login_page'))
        return render_template("home.html", user_email=session.get('user_email'))

    @app.route("/logout")
    def logout():
        session.clear()
        return redirect(url_for('login_page'))

    @app.route("/account")
    def account_page():
        if 'user_id' not in session:
            return redirect(url_for('login_page'))
        user = User.query.get(session['user_id'])
        return render_template("account.html", user=user, user_email=session.get('user_email'))

    @app.route("/predict_page")
    def predict_page():
        if 'user_id' not in session:
            return redirect(url_for('login_page'))
        return render_template(
            "predict.html",
            prediction=None,
            risk_probability=None,
            doctor="",
            hospital="",
            lifestyle="",
            patient={},
            past_predictions=[],
            user_email=session.get('user_email')
        )

    @app.route("/reset")
    def reset_page():
        return render_template("reset.html")

    @app.route("/api/signup", methods=["POST"])
    def api_signup():
        data = request.get_json()
        name = data.get("name", "").strip()
        email = data.get("email", "").strip().lower()
        password = data.get("password", "")
        if not name or not email or not password:
            return jsonify({"success": False, "message": "Provide all fields"}), 400
        if User.query.filter_by(email=email).first():
            return jsonify({"success": False, "message": "Email already registered"}), 400
        user = User(name=name, email=email, password_hash=hash_password(password))
        db.session.add(user)
        db.session.commit()
        return jsonify({"success": True, "message": "User created"}), 201

    @app.route("/past_predictions")
    def past_predictions_page():
        if "user_id" not in session:
            return redirect(url_for("login_page"))

        user = User.query.get(session["user_id"])
        results = Prediction.query.filter_by(user_id=user.id).order_by(Prediction.created_at.desc()).all()

        past_predictions = []
        for p in results:
            data = json.loads(p.input_json)
            pred_text = p.prediction
            if pred_text == "0":
                pred_text = "Low Risk"
            elif pred_text == "1":
                pred_text = "High Risk"
            elif pred_text == "2":
                pred_text = "Moderate Risk"

            past_predictions.append({
                "name": user.name,
                "age": data.get("age", "N/A"),
                "prediction": pred_text,
                "created_at": p.created_at.strftime("%d-%m-%Y %H:%M:%S")
            })

        return render_template("past_predictions.html", past_predictions=past_predictions, user_email=user.email)

    @app.route("/api/login", methods=["POST"])
    def api_login():
        data = request.get_json()
        email = data.get("email", "").strip().lower()
        password = data.get("password", "")
        user = User.query.filter_by(email=email).first()
        if not user or not check_password(password, user.password_hash):
            return jsonify({"success": False, "message": "Invalid credentials"}), 401
        session['user_id'] = user.id
        session['user_email'] = user.email
        return jsonify({"success": True, "message": "Login successful"}), 200

    @app.route("/predict", methods=["POST"])
    def predict():
        if 'user_id' not in session:
            return redirect(url_for('login_page'))
        try:
            data = request.form
            input_features = {
                'age': float(data.get('age', 0)),
                'sex': int(data.get('sex', 0)),
                'chest_pain_type': int(data.get('chest_pain_type', 0)),
                'resting_blood_pressure': float(data.get('resting_blood_pressure', 0)),
                'cholestoral': float(data.get('cholestoral', 0)),
                'fasting_blood_sugar': int(data.get('fasting_blood_sugar', 0)),
                'rest_ecg': int(data.get('rest_ecg', 0)),
                'Max_heart_rate': float(data.get('Max_heart_rate', 0)),
                'exercise_induced_angina': int(data.get('exercise_induced_angina', 0)),
                'oldpeak': float(data.get('oldpeak', 0)),
                'slope': int(data.get('slope', 0)),
                'vessels_colored_by_flourosopy': int(data.get('vessels_colored_by_flourosopy', 0)),
                'thalassemia': int(data.get('thalassemia', 0))
            }

            X = preprocess_input(input_features)
            prediction = model.predict(X)[0]
            risk_probability = float(model.predict_proba(X)[0][1])

            user_id = session['user_id']
            pred_str = str(prediction)
            new_prediction = Prediction(
                user_id=user_id,
                input_json=json.dumps(input_features),
                prediction=pred_str,
                probability=risk_probability
            )
            db.session.add(new_prediction)
            db.session.commit()

            return render_template(
                "predict.html",
                prediction=prediction,
                risk_probability=risk_probability,
                doctor="Cardiologist",
                hospital="City Heart Hospital",
                lifestyle="Maintain healthy diet, exercise regularly, avoid smoking, reduce stress.",
                patient=input_features,
                past_predictions=[],
                user_email=session.get('user_email')
            )
        except Exception as e:
            return render_template(
                "predict.html",
                error=f"Error processing form: {str(e)}",
                prediction=None,
                risk_probability=None,
                doctor="",
                hospital="",
                lifestyle="",
                patient={},
                past_predictions=[],
                user_email=session.get('user_email')
            )

    @app.route("/upload_file", methods=["POST"])
    def upload_file():
        if 'user_id' not in session:
            return jsonify({"success": False, "message": "Login required"}), 401
        file = request.files.get("file")
        if not file:
            return jsonify({"error": "No file uploaded"}), 400
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        # Example autofill
        data = {
            "age": 54,
            "sex": 1,
            "chest_pain_type": 2,
            "resting_blood_pressure": 140,
            "cholestoral": 230,
            "fasting_blood_sugar": 0,
            "rest_ecg": 1,
            "Max_heart_rate": 150,
            "exercise_induced_angina": 0,
            "oldpeak": 1.2,
            "slope": 1,
            "vessels_colored_by_flourosopy": 0,
            "thalassemia": 2
        }
        return jsonify(data), 200

    return app

if __name__ == "__main__":
    app = create_app()
    app.run(debug=True)
