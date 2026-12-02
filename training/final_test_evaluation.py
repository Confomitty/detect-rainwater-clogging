import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "final"
MODELS = ROOT / "models"

print("\nLoading test dataset and models...")

test = pd.read_csv(DATA / "test.csv")
y_test = test["waterlogged"].astype(int)

original_model = joblib.load(
    MODELS / "random_forest.joblib"
)

tuned_model = joblib.load(
    MODELS / "random_forest_tuned.joblib"
)

# Get the exact features used by each model
with open(MODELS / "model_results.json") as f:
    original_results = json.load(f)

with open(MODELS / "tuning_results.json") as f:
    tuning_results = json.load(f)

original_features = original_results["features_used"]
tuned_features = tuning_results["features_used"]

X_original = test[original_features].copy()
X_tuned = test[tuned_features].copy()


def evaluate(name, model, X, y):

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    results = {
        "model": name,
        "accuracy": accuracy_score(y, predictions),
        "balanced_accuracy": balanced_accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions, zero_division=0),
        "f1_score": f1_score(y, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y, probabilities),
        "pr_auc": average_precision_score(y, probabilities),
        "confusion_matrix": confusion_matrix(y, predictions).tolist()
    }

    print(f"\n========== {name} ==========")

    for metric, value in results.items():
        if metric != "confusion_matrix" and metric != "model":
            print(f"{metric}: {value:.4f}")

    print("\nConfusion Matrix:")
    print(np.array(results["confusion_matrix"]))

    print("\nClassification Report:")
    print(classification_report(y, predictions, zero_division=0))

    return results


original = evaluate(
    "Original Random Forest (37 features)",
    original_model,
    X_original,
    y_test
)

tuned = evaluate(
    "Tuned Random Forest (20 features)",
    tuned_model,
    X_tuned,
    y_test
)

# Comparison table
comparison = pd.DataFrame([
    {k: v for k, v in original.items()
     if k not in ["confusion_matrix"]},
    {k: v for k, v in tuned.items()
     if k not in ["confusion_matrix"]}
])

print("\n========== FINAL TEST COMPARISON ==========")
print(comparison.to_string(index=False))

comparison.to_csv(
    MODELS / "final_test_comparison.csv",
    index=False
)

with open(MODELS / "final_test_results.json", "w") as f:
    json.dump({
        "original_random_forest": original,
        "tuned_random_forest": tuned
    }, f, indent=4)

print("\nResults saved in models/")
print("Final test evaluation completed!")
