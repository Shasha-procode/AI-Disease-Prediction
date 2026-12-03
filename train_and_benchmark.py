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

# 1. Configure datasets with your exact folder & CSV filenames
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

# 2. Define models to benchmark
MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Support Vector Machine": CalibratedClassifierCV(SVC(random_state=42)),
    "XGBoost": XGBClassifier(eval_metric="logloss", random_state=42)
}

os.makedirs("models", exist_ok=True)
benchmark_results = {}

for disease, config in DATASETS.items():
    print(f"\n--- Training & Benchmarking: {disease.upper()} ---")
    
    # Special handling for Breast Cancer dataset (supports both headerless and standard CSVs)
    if disease == "breast_cancer":
        df_check = pd.read_csv(config["path"], nrows=1)
        if "diagnosis" not in df_check.columns:
            df = pd.read_csv(config["path"], header=None)
            # Column 0 is ID, Column 1 is Diagnosis ('M'/'B'), Columns 2-31 are features
            df = df.drop(columns=[0])
            df = df.rename(columns={1: "diagnosis"})
        else:
            df = pd.read_csv(config["path"])
            df = df.drop(columns=[col for col in ["id", "Unnamed: 32"] if col in df.columns])
            
        # Map 'M' -> 1 and 'B' -> 0 unconditionally (handles pandas string & object dtypes)
        df["diagnosis"] = df["diagnosis"].astype(str).str.strip().replace({"M": 1, "B": 0, "1": 1, "0": 0})
        df["diagnosis"] = pd.to_numeric(df["diagnosis"], errors="coerce")
        
        # Convert all feature column names to strings for scikit-learn compatibility
        df.columns = df.columns.astype(str)
    else:
        df = pd.read_csv(config["path"])
        
    # Drop any rows where target is missing
    df = df.dropna(subset=[config["target"]])
    
    X = df.drop(columns=[config["target"]])
    y = df[config["target"]].astype(int)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    benchmark_results[disease] = {}
    best_score = 0
    best_pipeline = None
    best_model_name = ""

    for name, classifier in MODELS.items():
        # Build a clean preprocessing + model pipeline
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
        
        # Select best model based on F1-Score (crucial for medical diagnosis)
        if metrics["F1_Score"] > best_score:
            best_score = metrics["F1_Score"]
            best_pipeline = pipeline
            best_model_name = name

    # Save the winning pipeline
    joblib.dump(best_pipeline, config["model_save_path"])
    print(f"--> Saved Best Model ({best_model_name}) to {config['model_save_path']}")

# Save all metrics to JSON so you can display them in your web app
with open("models/benchmark_metrics.json", "w") as f:
    json.dump(benchmark_results, f, indent=4)

print("\nAll benchmarks saved to models/benchmark_metrics.json!")
