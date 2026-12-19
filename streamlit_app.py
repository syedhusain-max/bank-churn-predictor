"""Bank Customer Churn Predictor: Streamlit app.

Run locally:  streamlit run streamlit_app.py
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import xgboost as xgb

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from features import (
    GEOGRAPHIES,
    REQUIRED_COLUMNS,
    group_contributions,
    to_features,
)

st.set_page_config(page_title="Bank Churn Predictor", page_icon="🏦", layout="wide")


@st.cache_resource
def load_model():
    booster = xgb.Booster()
    booster.load_model(str(ROOT / "models" / "xgb_model.json"))
    info = json.loads((ROOT / "models" / "model_info.json").read_text())
    return booster, info


BOOSTER, INFO = load_model()
THRESHOLD = INFO["threshold"]


def risk_band(prob: float) -> str:
    if prob >= THRESHOLD:
        return "High"
    if prob >= THRESHOLD / 2:
        return "Medium"
    return "Low"


def predict(features: pd.DataFrame):
    dm = xgb.DMatrix(features)
    return BOOSTER.predict(dm), BOOSTER.predict(dm, pred_contribs=True)[:, :-1]


def suggested_actions(row: pd.Series, reasons) -> list:
    """Retention ideas, only for factors the bank can influence and that raise this customer's risk."""
    raising = {name for name, _, value in reasons if value > 0}
    actions = []
    if "Active member" in raising and row["IsActiveMember"] < 0.5:
        actions.append(
            "Re-engage: a personalised offer or a relationship-manager call to make them active again."
        )
    if "Number of products" in raising and row["NumOfProducts"] <= 1:
        actions.append(
            "Cross-sell a second product. Customers with two products churn least in this data."
        )
    if "Number of products" in raising and row["NumOfProducts"] >= 3:
        actions.append(
            "Review product fit. Customers holding 3–4 products churn more here, which may mean overselling."
        )
    if "Account balance" in raising and row["Balance"] > 0:
        actions.append(
            "Offer priority service: this is a customer with money at the bank worth protecting."
        )
    return actions or [
        "No specific action. The main drivers are not things the bank can change directly."
    ]


# ------------------------------------------------------------------------------ page
st.title("🏦 Bank Customer Churn Predictor")
st.caption(
    "Predicts how likely a bank customer is to leave, and explains **why** for that customer. "
    "XGBoost model with SHAP explanations, trained on 10,000 bank customers."
)

tab_one, tab_batch, tab_model = st.tabs(
    ["Single customer", "Score a file", "How good is the model?"]
)

PRESETS = {
    "loyal": {
        "geo": "France", "gender": "Female", "age": 35, "score": 720, "tenure": 7,
        "balance": 0.0, "products": 2, "card": True, "active": True, "salary": 90000.0,
    },
    "risky": {
        "geo": "Germany", "gender": "Female", "age": 52, "score": 600, "tenure": 2,
        "balance": 125000.0, "products": 1, "card": True, "active": False, "salary": 110000.0,
    },
}


def load_preset(name):
    for key, value in PRESETS[name].items():
        st.session_state[key] = value


for key, value in PRESETS["loyal"].items():
    st.session_state.setdefault(key, value)

with tab_one:
    left, right = st.columns([1, 1.3], gap="large")
    with left:
        st.subheader("Customer details")
        b1, b2 = st.columns(2)
        b1.button(
            "Example: loyal customer",
            on_click=load_preset,
            args=("loyal",),
            use_container_width=True,
        )
        b2.button(
            "Example: at-risk customer",
            on_click=load_preset,
            args=("risky",),
            use_container_width=True,
        )
        c1, c2 = st.columns(2)
        c1.selectbox("Country", GEOGRAPHIES, key="geo")
        c2.radio("Gender", ["Female", "Male"], key="gender", horizontal=True)
        st.slider("Age", 18, 92, key="age")
        st.slider("Credit score", 350, 850, key="score")
        st.slider("Years with the bank", 0, 10, key="tenure")
        st.number_input("Account balance", min_value=0.0, step=1000.0, key="balance")
        st.number_input(
            "Estimated yearly salary", min_value=0.0, step=1000.0, key="salary"
        )
        st.slider("Number of bank products", 1, 4, key="products")
        c3, c4 = st.columns(2)
        c3.checkbox("Has a credit card", key="card")
        c4.checkbox("Active member", key="active")

    s = st.session_state
    raw = pd.DataFrame(
        [
            {
                "CreditScore": s.score,
                "Geography": s.geo,
                "Gender": s.gender,
                "Age": s.age,
                "Tenure": s.tenure,
                "Balance": s.balance,
                "NumOfProducts": s.products,
                "HasCrCard": int(s.card),
                "IsActiveMember": int(s.active),
                "EstimatedSalary": s.salary,
            }
        ]
    )
    feats = to_features(raw)
    prob, contribs = predict(feats)
    prob = float(prob[0])
    reasons = group_contributions(contribs[0], feats.iloc[0])
    band = risk_band(prob)

    with right:
        st.subheader("Prediction")
        colour = {"High": "🔴", "Medium": "🟠", "Low": "🟢"}[band]
        m1, m2 = st.columns(2)
        m1.metric("Chance of leaving", f"{prob:.0%}")
        m2.metric("Risk level", f"{colour} {band}")
        st.progress(min(prob, 1.0))
        st.caption(
            f"Average customer: {INFO['base_churn_rate']:.0%}. 'High' starts at {THRESHOLD:.0%}."
        )

        st.subheader("Why? Top reasons for this customer")
        top = reasons[:6][::-1]
        fig, ax = plt.subplots(figsize=(6, 3.2))
        ax.barh(
            [f"{n}: {v}" for n, v, _ in top],
            [c for *_, c in top],
            color=["#d64545" if c > 0 else "#2e8b57" for *_, c in top],
        )
        ax.axvline(0, color="black", lw=0.8)
        ax.set_xlabel("← lowers risk        raises risk →")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        for name, value, c in reasons[:3]:
            st.write(
                f"- **{name} ({value})** {'raises' if c > 0 else 'lowers'} the risk."
            )

        st.subheader("Suggested retention actions")
        for action in suggested_actions(feats.iloc[0], reasons):
            st.write(f"- {action}")

with tab_batch:
    st.subheader("Score many customers at once")
    st.write(
        "Upload a CSV with these columns: "
        + ", ".join(f"`{c}`" for c in REQUIRED_COLUMNS)
    )
    sample = ROOT / "data" / "sample_customers.csv"
    if sample.exists():
        st.download_button(
            "Download a sample file",
            sample.read_bytes(),
            "sample_customers.csv",
            "text/csv",
        )
    upload = st.file_uploader("CSV file", type="csv")
    if upload is not None:
        try:
            df = pd.read_csv(upload)
            probs, _ = predict(to_features(df))
        except (ValueError, KeyError, UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as err:
            st.error(f"Could not score this file: {err}")
        else:
            df.insert(0, "churn_probability", probs.round(3))
            df.insert(1, "risk_level", [risk_band(p) for p in probs])
            df = df.sort_values("churn_probability", ascending=False)
            counts = df["risk_level"].value_counts()
            k1, k2, k3 = st.columns(3)
            k1.metric("High risk", int(counts.get("High", 0)))
            k2.metric("Medium risk", int(counts.get("Medium", 0)))
            k3.metric("Low risk", int(counts.get("Low", 0)))
            st.dataframe(df, use_container_width=True, hide_index=True)
            st.download_button(
                "Download scored file",
                df.to_csv(index=False).encode(),
                "scored_customers.csv",
                "text/csv",
            )

with tab_model:
    st.subheader("Model comparison on unseen test customers")
    results = ROOT / "outputs" / "RESULTS.md"
    if results.exists():
        st.markdown(results.read_text())
    for name, caption in [
        (
            "model_comparison.png",
            "ROC and precision-recall curves for all three models",
        ),
        ("shap_summary.png", "What drives churn across all test customers (SHAP)"),
        ("confusion_matrix.png", "XGBoost: right and wrong predictions"),
    ]:
        path = ROOT / "outputs" / name
        if path.exists():
            st.image(str(path), caption=caption)
    st.info(
        "**Limits:** trained on one public dataset of European bank customers. It uses gender and country, "
        "which a real bank would need to review for fairness. It's a portfolio demo, not a production model."
    )
