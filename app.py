"""Streamlit interface for the credit-card fraud classifier."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from ml_pipeline import predict_transaction, train_and_evaluate

MODEL_PATH = Path("models/fraud_model.joblib")
st.set_page_config(page_title="FraudWatch | Fraud Classifier", page_icon="🛡️", layout="wide")


@st.cache_resource(show_spinner="Training a leakage-safe pipeline…")
def train_uploaded_file(file_bytes: bytes) -> dict:
    return train_and_evaluate(pd.read_csv(BytesIO(file_bytes))).artifact()


@st.cache_resource(show_spinner="Loading saved model…")
def load_saved_model(path: str) -> dict:
    return joblib.load(path)


def format_metric(value: float | int) -> str:
    return f"{value:.3f}" if isinstance(value, float) else f"{value:,}"


def serialise_model(artifact: dict) -> bytes:
    buffer = BytesIO()
    joblib.dump(artifact, buffer)
    return buffer.getvalue()


st.title("🛡️ FraudWatch")
st.caption("Credit-card fraud classification for decision support. Predictions are not guaranteed to be correct.")

with st.sidebar:
    st.header("Model source")
    uploaded = st.file_uploader("Training dataset (CSV)", type="csv", help="Numeric feature columns plus Class: 0 legitimate, 1 fraud.")
    st.caption("Upload data for an in-session model, or run train.py to create a reusable saved pipeline.")

artifact, source = None, None
try:
    if uploaded is not None:
        artifact, source = train_uploaded_file(uploaded.getvalue()), "Uploaded dataset"
    elif MODEL_PATH.exists():
        artifact, source = load_saved_model(str(MODEL_PATH)), "Saved pipeline"
except (ValueError, pd.errors.ParserError, OSError, KeyError) as error:
    st.error(f"Unable to prepare the model: {error}")

if artifact is None:
    st.info("Upload a compatible CSV in the sidebar, or train a reusable model with `py train.py --data path/to/data.csv`.")
    st.stop()

metrics = artifact["metrics"]
st.success(f"Ready — {source}. Training and prediction use the same fitted scikit-learn pipeline.")
for column, label, key in zip(st.columns(6), ["Accuracy", "Precision", "Recall", "F1-score", "ROC-AUC", "PR-AUC"], ["accuracy", "precision", "recall", "f1_score", "roc_auc", "pr_auc"]):
    column.metric(label, format_metric(metrics[key]))

prediction_tab, evaluation_tab, model_tab = st.tabs(["Predict transaction", "Evaluation", "Model details"])
with prediction_tab:
    st.subheader("Assess a transaction")
    st.write("Enter feature values from the same schema used for training.")
    with st.form("transaction_form"):
        inputs = {}
        input_columns = st.columns(3)
        for index, name in enumerate(artifact["feature_names"]):
            with input_columns[index % 3]:
                inputs[name] = st.number_input(name, value=0.0, format="%.6f")
        submitted = st.form_submit_button("Calculate fraud risk", type="primary")
    if submitted:
        label, fraud_probability = predict_transaction(artifact, inputs)
        left, right = st.columns(2)
        left.metric("Fraud probability", f"{fraud_probability:.2%}")
        right.metric("Legitimate probability", f"{1 - fraud_probability:.2%}")
        if label:
            st.error("Potential Fraudulent Transaction — review before taking action.")
        else:
            st.success("Legitimate Transaction — continue to apply your normal controls.")

with evaluation_tab:
    st.subheader("Held-out test-set evaluation")
    st.caption("Stratified 80/20 split. Scaling fits only the training partition; class weighting addresses imbalance.")
    confusion = pd.DataFrame(artifact["confusion"], index=["Actual legitimate", "Actual fraud"], columns=["Predicted legitimate", "Predicted fraud"])
    st.dataframe(confusion, width="stretch")
    counts = artifact["class_counts"]
    st.bar_chart(pd.DataFrame({"Rows": [counts["legitimate"], counts["fraud"]]}, index=["Legitimate", "Fraud"]))
    st.caption(f"Dataset rows: {sum(counts.values()):,} · Training: {metrics['training_rows']:,} · Test: {metrics['test_rows']:,}")

with model_tab:
    st.subheader("Pipeline")
    st.code("StandardScaler → LogisticRegression(class_weight='balanced')", language=None)
    st.write(f"**Features:** {len(artifact['feature_names'])} numeric columns")
    st.caption("One saved artifact prevents preprocessing drift between training and inference.")
    if uploaded is not None:
        st.download_button("Download trained model", data=serialise_model(artifact), file_name="fraud_model.joblib", mime="application/octet-stream")
