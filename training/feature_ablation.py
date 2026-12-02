import json
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score,
    balanced_accuracy_score
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "final"
MODELS = ROOT / "models"

# Load datasets and previous feature importance
train = pd.read_csv(DATA / "train.csv")
val = pd.read_csv(DATA / "validation.csv")

importance = pd.read_csv(MODELS / "feature_importance.csv")

with open(MODELS / "model_results.json") as f:
    previous_results = json.load(f)

all_features = previous_results["features_used"]
top20 = importance.head(20)["feature"].tolist()
top10 = importance.head(10)["feature"].tolist()

experiments = {
    "Baseline - All Features": all_features,
    "Top 20 Features": top20,
    "Top 10 Features": top10
}

y_train = train["waterlogged"].astype(int)
y_val = val["waterlogged"].astype(int)

results = []

for experiment_name, features in experiments.items():

    print(f"\nRunning: {experiment_name}")

    X_train = train[features].copy()
    X_val = val[features].copy()

    numeric = X_train.select_dtypes(
        include=["number", "bool"]
    ).columns.tolist()

    categorical = [
        col for col in features if col not in numeric
    ]

    transformers = []

    if numeric:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median"))
        ])
        transformers.append(
            ("numeric", numeric_pipeline, numeric)
        )

    if categorical:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])
        transformers.append(
            ("categorical", categorical_pipeline, categorical)
        )

    preprocessor = ColumnTransformer(transformers)

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            max_depth=20,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        ))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)
    probabilities = model.predict_proba(X_val)[:, 1]

    result = {
        "experiment": experiment_name,
        "feature_count": len(features),
        "accuracy": accuracy_score(y_val, predictions),
        "balanced_accuracy": balanced_accuracy_score(y_val, predictions),
        "precision": precision_score(y_val, predictions, zero_division=0),
        "recall": recall_score(y_val, predictions, zero_division=0),
        "f1_score": f1_score(y_val, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_val, probabilities),
        "pr_auc": average_precision_score(y_val, probabilities)
    }

    results.append(result)

    print(f"Features: {len(features)}")
    print(f"Accuracy: {result['accuracy']:.4f}")
    print(f"F1-score: {result['f1_score']:.4f}")
    print(f"PR-AUC: {result['pr_auc']:.4f}")


# Save experiment comparison
results_df = pd.DataFrame(results)

results_df.to_csv(
    MODELS / "feature_ablation_results.csv",
    index=False
)

print("\n========== EXPERIMENT COMPARISON ==========")
print(results_df.to_string(index=False))

print("\nResults saved to models/feature_ablation_results.csv")
print("\nFeature ablation completed!")
