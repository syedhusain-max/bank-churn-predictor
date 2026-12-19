"""Turns raw bank-customer rows into model features. Shared by training and the app,
so both always prepare data in exactly the same way."""

import pandas as pd

GEOGRAPHIES = ["France", "Germany", "Spain"]
NUMERIC = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]
FEATURES = NUMERIC + ["Gender_Male"] + [f"Geography_{g}" for g in GEOGRAPHIES]
REQUIRED_COLUMNS = NUMERIC + ["Gender", "Geography"]
LABEL = "Exited"

# Plain-English names for explanations.
FRIENDLY = {
    "CreditScore": "Credit score",
    "Age": "Age",
    "Tenure": "Years with the bank",
    "Balance": "Account balance",
    "NumOfProducts": "Number of products",
    "HasCrCard": "Has a credit card",
    "IsActiveMember": "Active member",
    "EstimatedSalary": "Estimated salary",
    "Gender_Male": "Gender",
    "Country": "Country",
}


def check_columns(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")


def to_features(df: pd.DataFrame) -> pd.DataFrame:
    check_columns(df)
    out = pd.DataFrame(index=df.index)
    for col in NUMERIC:
        out[col] = pd.to_numeric(df[col], errors="raise").astype(float)
    gender = df["Gender"].astype(str).str.strip().str.lower()
    bad_gender = set(gender) - {"male", "female"}
    if bad_gender:
        raise ValueError(
            f"Gender must be Male or Female, got: {', '.join(sorted(bad_gender))}"
        )
    out["Gender_Male"] = (gender == "male").astype(float)
    geo = df["Geography"].astype(str).str.strip()
    unknown = set(geo) - set(GEOGRAPHIES)
    if unknown:
        raise ValueError(
            f"Geography must be one of {GEOGRAPHIES}, got: {', '.join(sorted(unknown))}"
        )
    for g in GEOGRAPHIES:
        out[f"Geography_{g}"] = (geo == g).astype(float)
    return out[FEATURES]


def group_contributions(contribs, row: pd.Series) -> list:
    """Combine per-feature SHAP values (one row, bias excluded) into readable reasons.

    The three Geography columns are merged into one 'Country' reason.
    Returns a list of (name, shown_value, contribution) sorted by impact.
    """
    reasons = []
    geo_total = 0.0
    country = next((g for g in GEOGRAPHIES if row[f"Geography_{g}"] == 1), "Unknown")
    for feat, value in zip(FEATURES, contribs):
        if feat.startswith("Geography_"):
            geo_total += float(value)
            continue
        reasons.append((FRIENDLY[feat], format_value(feat, row[feat]), float(value)))
    reasons.append((FRIENDLY["Country"], country, geo_total))
    return sorted(reasons, key=lambda r: abs(r[2]), reverse=True)


def format_value(feat: str, value: float) -> str:
    if feat in ("HasCrCard", "IsActiveMember"):
        return "Yes" if value >= 0.5 else "No"
    if feat == "Gender_Male":
        return "Male" if value >= 0.5 else "Female"
    if feat in ("Balance", "EstimatedSalary"):
        return f"{value:,.0f}"
    return f"{value:g}"
