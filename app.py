from datetime import datetime
import json
import os
import sqlite3

import joblib
import numpy as np
import pandas as pd
from flask import Flask, render_template, request
from PIL import Image
import tensorflow as tf

from shap_explainer import generate_shap_plot

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
INSTANCE_DIR = os.path.join(BASE_DIR, "instance")
DB_PATH = os.path.join(INSTANCE_DIR, "predictions.db")

# Load upgraded scikit-learn Pipelines saved via joblib
cancer_model = joblib.load("models/cancer_best_model.pkl")
diabetes_model = joblib.load("models/diabetes_best_model.pkl")
heart_model = joblib.load("models/heart_best_model.pkl")

# Load trained Deep Learning Chest X-Ray CNN model
xray_model = tf.keras.models.load_model("models/xray_mobilenetv2.keras")

FIELDS = {
    "heart": [
        ("thalach", "Max Heart Rate", 60, 220),
        ("cp", "Chest Pain Type", 0, 3),
        ("ca", "Major Vessels", 0, 3),
        ("thal", "Thalassemia", 1, 3),
        ("oldpeak", "ST Depression", 0, 7),
        ("age", "Age", 1, 120),
        ("chol", "Cholesterol", 80, 600),
        ("trestbps", "Resting BP", 70, 250),
    ],
    "cancer": [
        ("concave_points_worst", "Worst Concave Points", 0, 1),
        ("perimeter_worst", "Worst Perimeter", 1, 300),
        ("concave_points_mean", "Mean Concave Points", 0, 1),
        ("radius_worst", "Worst Radius", 1, 50),
        ("perimeter_mean", "Mean Perimeter", 1, 250),
        ("area_worst", "Worst Area", 1, 5000),
        ("radius_mean", "Mean Radius", 1, 40),
        ("area_mean", "Mean Area", 1, 3000),
    ],
    "diabetes": [
        ("Pregnancies", "Pregnancies", 0, 20),
        ("Glucose", "Glucose", 0, 300),
        ("BloodPressure", "Blood Pressure", 0, 200),
        ("SkinThickness", "Skin Thickness", 0, 100),
        ("Insulin", "Insulin", 0, 900),
        ("BMI", "BMI", 0, 80),
        ("DiabetesPedigreeFunction", "Diabetes Pedigree Function", 0, 3),
        ("Age", "Age", 1, 120),
    ],
}


def init_db():
    os.makedirs(INSTANCE_DIR, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                condition_name TEXT NOT NULL,
                result TEXT NOT NULL,
                probability INTEGER NOT NULL,
                confidence INTEGER NOT NULL,
                risk_level TEXT NOT NULL,
                input_values TEXT NOT NULL,
                top_factors TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )


def validate_features(condition_name):
    features = []
    clean_values = {}
    errors = []
    for field, label, min_value, max_value in FIELDS[condition_name]:
        raw_value = request.form.get(field, "").strip()
        try:
            value = float(raw_value)
        except ValueError:
            errors.append(f"{label} must be a number.")
            continue
        if value < min_value or value > max_value:
            errors.append(f"{label} must be between {min_value} and {max_value}.")
        features.append(value)
        clean_values[label] = raw_value
    return features, clean_values, errors


def positive_probability(model, data):
    if not hasattr(model, "predict_proba"):
        return None
    probabilities = model.predict_proba(data)[0]
    classes = list(getattr(model, "classes_", []))
    positive_index = classes.index(1) if 1 in classes else len(probabilities) - 1
    return round(float(probabilities[positive_index]) * 100)


def risk_level(probability, positive):
    if probability is None:
        return "HIGH RISK" if positive else "LOW RISK"
    if probability >= 65:
        return "HIGH RISK"
    if probability >= 35:
        return "MEDIUM RISK"
    return "LOW RISK"


def top_factors(model, condition_name):
    estimator = model.named_steps["classifier"] if hasattr(model, "named_steps") else model
    importances = getattr(estimator, "feature_importances_", None)

    if importances is None and hasattr(estimator, "coef_"):
        importances = np.abs(estimator.coef_[0])

    labels = [label for _, label, _, _ in FIELDS[condition_name]]
    if importances is None:
        return [{"name": label, "importance": 0} for label in labels[:4]]
    ranked = sorted(zip(labels, importances), key=lambda item: item[1], reverse=True)[:4]
    total = sum(value for _, value in ranked) or 1
    return [{"name": name, "importance": round((value / total) * 100)} for name, value in ranked]


def save_prediction(condition_name, result, probability, confidence, level, values, factors):
    created_at = datetime.now().strftime("%d %b %Y, %I:%M %p")
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute(
            """
            INSERT INTO predictions
            (condition_name, result, probability, confidence, risk_level, input_values, top_factors, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                condition_name,
                result,
                probability,
                confidence,
                level,
                json.dumps(values),
                json.dumps(factors),
                created_at,
            ),
        )
        return cursor.lastrowid, created_at


def run_prediction(condition_name, model, positive_label, negative_label, template_name):
    features, values, errors = validate_features(condition_name)
    if errors:
        return render_template(
            template_name.replace("-result", ""),
            errors=errors,
            previous_values=request.form,
        )

    feature_names = [field for field, _, _, _ in FIELDS[condition_name]]
    data = pd.DataFrame([features], columns=feature_names)

    prediction = model.predict(data)[0]
    is_positive = int(prediction) == 1
    result = positive_label if is_positive else negative_label
    probability = positive_probability(model, data)
    if probability is None:
        probability = 100 if is_positive else 0
    confidence = max(probability, 100 - probability)
    level = risk_level(probability, is_positive)
    factors = top_factors(model, condition_name)
    prediction_id, created_at = save_prediction(condition_name, result, probability, confidence, level, values, factors)

    # Generate personalized SHAP explanation plot
    labels = [label for _, label, _, _ in FIELDS[condition_name]]
    shap_image = generate_shap_plot(model, data, labels, prediction_id)

    return render_template(
        template_name,
        prediction_id=prediction_id,
        prediction_text=result,
        probability=probability,
        confidence=confidence,
        risk_level=level,
        values=values,
        top_factors=factors,
        created_at=created_at,
        shap_image=shap_image,
    )


def get_prediction(prediction_id):
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute("SELECT * FROM predictions WHERE id = ?", (prediction_id,)).fetchone()
    if not row:
        return None
    item = dict(row)
    item["input_values"] = json.loads(item["input_values"])
    item["top_factors"] = json.loads(item["top_factors"])
    return item


init_db()


@app.route("/")
def login():
    return render_template("login.html")


@app.route("/index")
def home():
    return render_template("index.html")


@app.route("/benchmarks")
def benchmarks():
    metrics_path = os.path.join(BASE_DIR, "models", "benchmark_metrics.json")
    with open(metrics_path, "r") as f:
        metrics = json.load(f)
    return render_template("benchmarks.html", metrics=metrics)


@app.route("/history")
def history():
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT 20").fetchall()
    return render_template("patient-history.html", predictions=rows)


@app.route("/report/<int:prediction_id>")
def report(prediction_id):
    prediction = get_prediction(prediction_id)
    shap_rel = f"shap_plots/shap_{prediction_id}.png"
    shap_image = shap_rel if os.path.exists(os.path.join(BASE_DIR, "static", shap_rel)) else None
    return render_template("report.html", prediction=prediction, shap_image=shap_image)


@app.route("/heart")
def heart():
    return render_template("heart.html")


@app.route("/predict_heart", methods=["POST"])
def predict_heart():
    return run_prediction("heart", heart_model, "Positive", "Negative", "heart-result.html")


@app.route("/cancer")
def cancer():
    return render_template("breast-cancer.html")


@app.route("/predict_cancer", methods=["POST"])
def predict_cancer():
    return run_prediction("cancer", cancer_model, "Malignant", "Benign", "breast-result.html")


@app.route("/diabetes")
def diabetes():
    return render_template("diabetes.html")


@app.route("/predict_diabetes", methods=["POST"])
def predict_diabetes():
    return run_prediction("diabetes", diabetes_model, "Diabetic", "Non-Diabetic", "diabetes-result.html")


@app.route("/xray")
def xray():
    return render_template("xray.html")


@app.route("/predict_xray", methods=["POST"])
def predict_xray():
    file = request.files.get("xray_image")
    if not file:
        return render_template("xray.html")

    os.makedirs(os.path.join(BASE_DIR, "static", "uploads"), exist_ok=True)
    filename = f"xray_{datetime.now().strftime('%Y%m%d%H%M%S')}.png"
    save_path = os.path.join(BASE_DIR, "static", "uploads", filename)
    file.save(save_path)

    img = Image.open(save_path).convert("RGB").resize((224, 224))
    arr = np.expand_dims(np.array(img) / 255.0, axis=0)
    prob = float(xray_model.predict(arr)[0][0])

    is_pneumonia = prob >= 0.5
    result = "Pneumonia Detected" if is_pneumonia else "Normal"
    confidence = round((prob if is_pneumonia else 1 - prob) * 100, 2)

    save_prediction(
        "chest_xray",
        result,
        round(prob * 100),
        round(confidence),
        "HIGH RISK" if is_pneumonia else "LOW RISK",
        {"Image": filename},
        [{"name": "CNN Visual Features", "importance": 100}],
    )

    return render_template("xray.html", result=result, confidence=confidence, uploaded_image=f"uploads/{filename}")


if __name__ == "__main__":
    app.run(debug=True)

