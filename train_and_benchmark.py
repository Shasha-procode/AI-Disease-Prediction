import os
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Exact 8 features expected by your Flask HTML forms (app.py FIELDS)
SELECTED_FEATURES = {
    "diabetes": [
        "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
        "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
    ],
    "heart": [
        "thalach", "cp", "ca", "thal", "oldpeak", "age", "chol", "trestbps"
    ],
    "breast_cancer": [
        "concave_points_worst", "perimeter_worst", "concave_points_mean", "radius_worst",
        "perimeter_mean", "area_worst", "radius_mean", "area_mean"
    ]
}

WDBC_COLUMNS = [
    "id", "diagnosis",
    "radius_mean", "texture_mean", "perimeter_mean", "area_mean", "smoothness_mean",
    "compactness_mean", "concavity_mean", "concave_points_mean", "symmetry_mean", "fractal_dimension_mean",
    "radius_se", "texture_se", "perimeter_se", "area_se", "smoothness_se",
    "compactness_se", "concavity_se", "concave_points_se", "symmetry_se", "fractal_dimension_se",
    "radius_worst", "texture_worst", "perimeter_worst", "area_worst", "smoothness_worst",
    "compactness_worst", "concavity_worst", "concave_points_worst", "symmetry_worst", "fractal_dimension_worst"
]

DATASETS = {
    "diabetes": {
        "path": "diabetes_data/diabetes_data.csv",
        "target": "Outcome",
        "model_save_path": "models/diabetes_best_model.pkl"
    },
    "heart": {
        "path": "Heart_disease_data/Heart_disease_data.csv",
        "target": "target",
        "model_save_path": "models/heart_best_model.pkl"
    },
    "breast_cancer": {
        "path": "breast_cancer_data/breast_cancer_data.csv",
        "target": "diagnosis",
        "model_save_path": "models/cancer_best_model.pkl"
    }
}

MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Support Vector Machine": CalibratedClassifierCV(SVC(random_state=42)),
    "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42)
}

os.makedirs("models", exist_ok=True)
benchmark_results = {}

for disease, config in DATASETS.items():
    print(f"\n--- Training & Benchmarking (8 Features): {disease.upper()} ---")
    
    if disease == "breast_cancer":
        df_check = pd.read_csv(config["path"], nrows=1)
        if "diagnosis" not in df_check.columns:
            df = pd.read_csv(config["path"], header=None, names=WDBC_COLUMNS)
        else:
            df = pd.read_csv(config["path"])
            df.columns = [c.replace(" ", "_") for c in df.columns]
            
        df["diagnosis"] = df["diagnosis"].astype(str).str.strip().replace({"M": 1, "B": 0, "1": 1, "0": 0})
        df["diagnosis"] = pd.to_numeric(df["diagnosis"], errors="coerce")
    else:
        df = pd.read_csv(config["path"])

    df = df.dropna(subset=[config["target"]])
    
    # Train ONLY on the exact 8 features collected by the web form
    X = df[SELECTED_FEATURES[disease]]
    y = df[config["target"]].astype(int)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    benchmark_results[disease] = {}
    best_score = 0
    best_pipeline = None
    best_model_name = ""

    for name, classifier in MODELS.items():
        pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", classifier)
        ])
        
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]
        
        metrics = {
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
            "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
            "F1_Score": round(f1_score(y_test, y_pred, zero_division=0), 4),
            "ROC_AUC": round(roc_auc_score(y_test, y_prob), 4)
        }
        benchmark_results[disease][name] = metrics
        print(f"{name}: {metrics}")
        
        if metrics["F1_Score"] > best_score:
            best_score = metrics["F1_Score"]
            best_pipeline = pipeline
            best_model_name = name

    joblib.dump(best_pipeline, config["model_save_path"])
    print(f"--> Saved 8-Feature Best Model ({best_model_name}) to {config['model_save_path']}")

with open("models/benchmark_metrics.json", "w") as f:
    json.dump(benchmark_results, f, indent=4)

print("\nDONE! All 3 models now expect the exact 8 form features.")
