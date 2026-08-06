# Credit Card Fraud Classifier

Streamlit deployment of the `classical_Ml (2).ipynb` analysis.

## Run locally

```powershell
py -m pip install -r requirements.txt
py -m streamlit run app.py
```

Upload a CSV with numeric feature columns and a binary `Class` target. The model uses class-weighted logistic regression to account for the severe class imbalance. The public credit-card dataset is not included because of its size and licensing/distribution considerations.

## Deploy to Streamlit Community Cloud

1. Push these files to a GitHub repository.
2. In Streamlit Community Cloud, create an app from that repository and select `app.py`.
3. The platform installs `requirements.txt` automatically.
