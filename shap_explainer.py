import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import shap

def generate_shap_plot(pipeline, input_df, feature_labels, prediction_id):
    """Generates a patient-specific SHAP bar chart safely for any classifier type."""
    try:
        os.makedirs("static/shap_plots", exist_ok=True)
        save_path = f"static/shap_plots/shap_{prediction_id}.png"

        imputer = pipeline.named_steps["imputer"]
        scaler = pipeline.named_steps["scaler"]
        classifier = pipeline.named_steps["classifier"]

        X_transformed = scaler.transform(imputer.transform(input_df))

        # 1. Try TreeExplainer (Random Forest / XGBoost)
        try:
            explainer = shap.TreeExplainer(classifier)
            shap_vals = explainer.shap_values(X_transformed)
            if isinstance(shap_vals, list):
                vals = shap_vals[1][0]
            elif len(shap_vals.shape) == 3:
                vals = shap_vals[0, :, 1]
            else:
                vals = shap_vals[0]
        except Exception:
            # 2. Try LinearExplainer (Logistic Regression)
            try:
                explainer = shap.LinearExplainer(classifier, X_transformed)
                vals = explainer.shap_values(X_transformed)[0]
            except Exception:
                # 3. Fallback KernelExplainer (SVM / CalibratedClassifierCV)
                background = np.zeros((1, X_transformed.shape[1]))
                explainer = shap.KernelExplainer(
                    lambda x: classifier.predict_proba(x)[:, 1], background
                )
                vals = explainer.shap_values(X_transformed, nsamples=50)[0]

        indices = np.argsort(np.abs(vals))
        sorted_vals = vals[indices]
        sorted_labels = [feature_labels[i] for i in indices]

        plt.figure(figsize=(7, 4))
        colors = ["#dc3545" if v > 0 else "#198754" for v in sorted_vals]
        plt.barh(sorted_labels, sorted_vals, color=colors)
        plt.axvline(0, color="black", linewidth=0.8)
        plt.xlabel("SHAP Impact on Disease Risk (Red = Increases Risk, Green = Lowers Risk)")
        plt.title("Personalized AI Explanation (SHAP Feature Contributions)")
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()

        return f"shap_plots/shap_{prediction_id}.png"
    except Exception as e:
        print(f"SHAP generation skipped: {e}")
        return None
