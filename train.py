"""Train and save the fraud-classification pipeline from a CSV dataset."""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from ml_pipeline import train_and_evaluate


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a credit-card fraud classifier.")
    parser.add_argument("--data", required=True, help="CSV file with numeric features and a Class column.")
    parser.add_argument("--model-output", default="models/fraud_model.joblib")
    parser.add_argument("--metrics-output", default="models/metrics.json")
    args = parser.parse_args()
    result = train_and_evaluate(pd.read_csv(args.data))
    model_path, metrics_path = Path(args.model_output), Path(args.metrics_output)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(result.artifact(), model_path)
    metrics_path.write_text(json.dumps({**result.metrics, "confusion_matrix": result.confusion, "class_counts": result.class_counts}, indent=2))
    print(json.dumps(result.metrics, indent=2))
    print(f"Saved reusable pipeline to {model_path}")


if __name__ == "__main__":
    main()
