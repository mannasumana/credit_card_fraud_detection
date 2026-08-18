# Credit Card Fraud Detection

A Streamlit application and reusable scikit-learn pipeline for identifying potentially fraudulent credit-card transactions. It is designed as a clear, interview-ready demonstration of an end-to-end imbalanced-classification workflow.

## Problem and approach

Fraud is the positive class (`Class = 1`); legitimate transactions are `0`. Because fraud data is highly imbalanced, accuracy alone is not enough. The project uses a `StandardScaler → LogisticRegression(class_weight="balanced")` pipeline and reports precision, recall, F1, ROC-AUC, PR-AUC, and a confusion matrix.

The supplied dataset is not committed to this repository. Use a CSV containing numeric feature columns and a binary `Class` target. The popular public credit-card dataset has fields such as `Time`, `Amount`, `V1`–`V28`, and `Class`.

## ML workflow

1. Validate the input schema, numeric features, missing values, and binary labels.
2. Create a stratified 80/20 train/test split.
3. Fit scaling and class-weighted logistic regression **only on the training set**.
4. Evaluate against the untouched test set.
5. Save the fitted pipeline, feature schema, metrics, and confusion matrix in one artifact.

This avoids data leakage and ensures Streamlit prediction uses exactly the preprocessing fitted during training. Class weighting is used instead of resampling, so no synthetic or resampled observations can contaminate the test set.

## Project structure

```text
app.py            Streamlit interface
ml_pipeline.py    Validation, training, evaluation, and inference helpers
train.py          Command-line training and model persistence
requirements.txt  Runtime dependencies
index.html        Existing static UI demo
app.js/styles.css Static UI assets
```

## Install and run

```powershell
py -m pip install -r requirements.txt
py train.py --data path\to\creditcard.csv
py -m streamlit run app.py
```

Training writes `models/fraud_model.joblib` and `models/metrics.json`; both are intentionally ignored by Git. The app automatically loads the saved pipeline. Alternatively, upload a compatible CSV in the sidebar to train an in-session model and download its artifact.

## Evaluation and model selection

The final model is a class-weighted logistic regression: a transparent baseline appropriate for this project. Its actual performance is produced only when you train with a dataset; no figures are fabricated in this repository. PR-AUC and recall are particularly important when comparing future candidates because the fraud class is rare.

## Streamlit application

The app provides a transaction form, fraud and legitimate probabilities, a clear review-oriented result, test metrics, a confusion matrix, class-distribution chart, and pipeline details. It explicitly frames outputs as decision support rather than guaranteed decisions.

## Future improvements

- Compare calibrated tree-based models and tune the decision threshold against review costs.
- Add cross-validation, experiment tracking, and data-drift monitoring.
- Add tests with a small synthetic fixture and a model card documenting dataset limitations.
- Add secure feature validation and audit logging before production use.
