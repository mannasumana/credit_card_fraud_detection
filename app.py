"""Interactive credit-card fraud classifier built from the original notebook."""

from io import BytesIO

import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


st.set_page_config(page_title="Fraud Classifier", page_icon="FC", layout="wide")


@st.cache_resource(show_spinner="Training classifier...")
def train_model(file_bytes: bytes):
    data = pd.read_csv(BytesIO(file_bytes))
    if "Class" not in data.columns:
        raise ValueError("The CSV must include a binary 'Class' target column.")
    if data["Class"].nunique() != 2:
        raise ValueError("The 'Class' column must contain exactly two classes.")

    features = data.drop(columns="Class")
    if features.empty or features.isna().any().any():
        raise ValueError("Feature columns must be present and contain no missing values.")
    if not all(pd.api.types.is_numeric_dtype(features[column]) for column in features.columns):
        raise ValueError("All feature columns must be numeric.")

    x_train, x_test, y_train, y_test = train_test_split(
        features, data["Class"], test_size=0.2, random_state=42, stratify=data["Class"]
    )
    pipeline = Pipeline(
        steps=[
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    )
    pipeline.fit(x_train, y_train)
    probability = pipeline.predict_proba(x_test)[:, 1]
    prediction = pipeline.predict(x_test)
    metrics = {
        "ROC-AUC": roc_auc_score(y_test, probability),
        "Average precision": average_precision_score(y_test, probability),
        "Fraud rows": int(data["Class"].sum()),
        "Rows": len(data),
    }
    report = pd.DataFrame(classification_report(y_test, prediction, output_dict=True)).transpose()
    return pipeline, features.columns.tolist(), metrics, report


st.title("Credit Card Fraud Classifier")
st.caption("Train a reproducible logistic-regression model and score a transaction from a compatible dataset.")

uploaded = st.file_uploader("Training CSV", type="csv", help="Include numeric feature columns and a binary Class column.")
if uploaded is None:
    st.info("Upload the credit-card dataset to begin.")
    st.stop()

try:
    model, feature_names, metrics, report = train_model(uploaded.getvalue())
except (ValueError, pd.errors.ParserError) as error:
    st.error(str(error))
    st.stop()

columns = st.columns(4)
for column, (name, value) in zip(columns, metrics.items()):
    column.metric(name, f"{value:.3f}" if isinstance(value, float) else f"{value:,}")

left, right = st.columns([3, 2])
with left:
    st.subheader("Held-out evaluation")
    st.dataframe(report.round(3), use_container_width=True)

with right:
    st.subheader("Score a transaction")
    defaults = {name: 0.0 for name in feature_names}
    with st.form("transaction"):
        values = {}
        for name in feature_names:
            values[name] = st.number_input(name, value=defaults[name], format="%.6f")
        submitted = st.form_submit_button("Calculate risk")
    if submitted:
        transaction = pd.DataFrame([values], columns=feature_names)
        risk = float(model.predict_proba(transaction)[0, 1])
        st.metric("Fraud probability", f"{risk:.2%}")
        st.warning("High-risk transaction" if risk >= 0.5 else "Low-risk transaction")
