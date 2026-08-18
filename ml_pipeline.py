"""Reusable, leakage-safe training and inference utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TARGET_COLUMN = "Class"
RANDOM_STATE = 42


@dataclass
class TrainingResult:
    pipeline: Pipeline
    feature_names: list[str]
    metrics: dict[str, float | int]
    confusion: list[list[int]]
    class_counts: dict[str, int]

    def artifact(self) -> dict[str, Any]:
        return {"pipeline": self.pipeline, "feature_names": self.feature_names, "metrics": self.metrics, "confusion": self.confusion, "class_counts": self.class_counts}


def validate_dataset(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Validate a standard fraud dataset before any split or fitting occurs."""
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"The CSV must include a '{TARGET_COLUMN}' target column.")
    features, target = data.drop(columns=TARGET_COLUMN), data[TARGET_COLUMN]
    if features.empty:
        raise ValueError("At least one feature column is required.")
    if data.isna().any().any():
        raise ValueError("The dataset contains missing values. Impute or remove them before training.")
    if not all(pd.api.types.is_numeric_dtype(features[name]) for name in features.columns):
        raise ValueError("All feature columns must be numeric.")
    if set(target.unique()) != {0, 1}:
        raise ValueError("The 'Class' column must contain binary labels 0 (legitimate) and 1 (fraud).")
    if target.value_counts().min() < 2:
        raise ValueError("Each class needs at least two rows for a stratified train/test split.")
    return features, target


def train_and_evaluate(data: pd.DataFrame, test_size: float = 0.2) -> TrainingResult:
    """Fit preprocessing on training data only and evaluate on an untouched test split."""
    features, target = validate_dataset(data)
    x_train, x_test, y_train, y_test = train_test_split(features, target, test_size=test_size, random_state=RANDOM_STATE, stratify=target)
    pipeline = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=1_000, class_weight="balanced", random_state=RANDOM_STATE))])
    pipeline.fit(x_train, y_train)
    predictions, probabilities = pipeline.predict(x_test), pipeline.predict_proba(x_test)[:, 1]
    metrics: dict[str, float | int] = {
        "accuracy": accuracy_score(y_test, predictions), "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0), "f1_score": f1_score(y_test, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y_test, probabilities), "pr_auc": average_precision_score(y_test, probabilities),
        "training_rows": len(x_train), "test_rows": len(x_test),
    }
    return TrainingResult(pipeline, features.columns.tolist(), metrics, confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(), {"legitimate": int((target == 0).sum()), "fraud": int((target == 1).sum())})


def predict_transaction(artifact: dict[str, Any], values: dict[str, float]) -> tuple[int, float]:
    """Score one transaction with the exact pipeline fitted during training."""
    names = artifact["feature_names"]
    probability = float(artifact["pipeline"].predict_proba(pd.DataFrame([[values[name] for name in names]], columns=names))[0, 1])
    return int(probability >= 0.5), probability
