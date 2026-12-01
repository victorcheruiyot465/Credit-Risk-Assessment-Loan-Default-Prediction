import json, os
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import RocCurveDisplay
import matplotlib.pyplot as plt
from .data import load_data
from .modeling import train_evaluate

def main():
    Path("artifacts").mkdir(exist_ok=True)
    df = load_data(os.getenv("LOAN_DATA"))
    models, metrics, X_test, y_test = train_evaluate(df)
    best = max(metrics, key=lambda x: x["roc_auc"])
    selected = best["model"]
    probabilities = models[selected].predict_proba(X_test)[:, 1]
    scored = X_test.copy()
    scored["estimated_default_probability"] = probabilities
    scored.to_csv("artifacts/scored_applications.csv", index=False)
    joblib.dump(models[selected], "artifacts/credit_risk_pipeline.joblib")
    Path("artifacts/metrics.json").write_text(json.dumps(metrics, indent=2))
    RocCurveDisplay.from_predictions(y_test, probabilities)
    plt.title(f"ROC curve — {selected}")
    plt.tight_layout()
    plt.savefig("artifacts/roc_curve.png", dpi=150)
    print(json.dumps(metrics, indent=2))
    print("\nDemo only: scores are not lending recommendations.")

if __name__ == "__main__":
    main()
