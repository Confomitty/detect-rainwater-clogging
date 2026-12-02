import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    average_precision_score,
    roc_auc_score
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "final"
MODELS = ROOT / "models"

model = joblib.load(MODELS / "random_forest_tuned.joblib")

with open(MODELS / "tuning_results.json") as f:
    config = json.load(f)

features = config["features_used"]

datasets = {
    "Train": pd.read_csv(DATA / "train.csv"),
    "Validation": pd.read_csv(DATA / "validation.csv"),
    "Test": pd.read_csv(DATA / "test.csv")
}

results = []

for name, df in datasets.items():

    X = df[features]
    y = df["waterlogged"].astype(int)

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    results.append({
        "Dataset": name,
        "Accuracy": accuracy_score(y, predictions),
        "F1": f1_score(y, predictions),
        "PR-AUC": average_precision_score(y, probabilities),
        "ROC-AUC": roc_auc_score(y, probabilities)
    })

results_df = pd.DataFrame(results)

print("\n========== OVERFITTING ANALYSIS ==========")
print(results_df.to_string(index=False))

train_accuracy = results_df.iloc[0]["Accuracy"]
val_accuracy = results_df.iloc[1]["Accuracy"]
test_accuracy = results_df.iloc[2]["Accuracy"]

print("\n========== PERFORMANCE GAPS ==========")
print(f"Train - Validation accuracy gap: {train_accuracy - val_accuracy:.4f}")
print(f"Train - Test accuracy gap: {train_accuracy - test_accuracy:.4f}")

results_df.to_csv(
    MODELS / "overfitting_analysis.csv",
    index=False
)

print("\nSaved: models/overfitting_analysis.csv")
