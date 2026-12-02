import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "final"
MODELS = ROOT / "models"

# Load model and validation data
model = joblib.load(MODELS / "random_forest.joblib")
validation = pd.read_csv(DATA / "validation.csv")

with open(MODELS / "model_results.json") as f:
    results = json.load(f)

features = results["features_used"]

X_val = validation[features].copy()
y_val = validation["waterlogged"].astype(int)

print("\n========== LEAKAGE AUDIT ==========")

suspicious_names = [
    "waterlogged",
    "waterlogging_risk_score",
    "risk_score",
    "observation_id",
    "label",
    "target"
]

for col in features:
    if any(term in col.lower() for term in suspicious_names):
        print("CHECK FEATURE:", col)

if not any(
    any(term in col.lower() for term in suspicious_names)
    for col in features
):
    print("No obvious direct target or risk-score columns found.")

print("\n========== PERMUTATION IMPORTANCE ==========")

importance = permutation_importance(
    model,
    X_val,
    y_val,
    scoring="average_precision",
    n_repeats=5,
    random_state=42,
    n_jobs=-1
)

importance_df = pd.DataFrame({
    "feature": features,
    "importance_mean": importance.importances_mean,
    "importance_std": importance.importances_std
}).sort_values("importance_mean", ascending=False)

print("\nTop 20 influential features:")
print(importance_df.head(20).to_string(index=False))

# Save results
output_path = MODELS / "feature_importance.csv"
importance_df.to_csv(output_path, index=False)

print(f"\nFeature importance saved to: {output_path}")

print("\n========== VALIDATION BASELINE ==========")
predictions = model.predict_proba(X_val)[:, 1]
print(
    "Validation PR-AUC:",
    round(average_precision_score(y_val, predictions), 4)
)

print("\nAnalysis completed.")
