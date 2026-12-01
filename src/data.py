from pathlib import Path
import numpy as np
import pandas as pd

FEATURES = ["loan_amount", "annual_income", "credit_score", "debt_to_income",
            "employment_years", "prior_delinquencies"]
REQUIRED = FEATURES + ["default"]

def make_demo_data(n=2500, seed=42):
    rng = np.random.default_rng(seed)
    income = rng.lognormal(10.7, 0.45, n)
    amount = rng.uniform(500, 30000, n)
    score = np.clip(rng.normal(660, 65, n), 300, 850)
    dti = np.clip(rng.beta(2.2, 5, n), 0, 1)
    years = rng.integers(0, 26, n)
    delinq = rng.poisson(0.35, n)
    logit = (-2.0 - (score - 650) / 75 + 3.2*dti + amount/income*2.0
             - years*0.035 + delinq*0.55)
    p = 1 / (1 + np.exp(-logit))
    return pd.DataFrame(dict(loan_amount=amount, annual_income=income,
        credit_score=score, debt_to_income=dti, employment_years=years,
        prior_delinquencies=delinq, default=rng.binomial(1, p)))

def load_data(path=None):
    df = pd.read_csv(path) if path else make_demo_data()
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    df = df[REQUIRED].dropna().copy()
    if not set(df["default"].unique()).issubset({0, 1}):
        raise ValueError("default must contain only 0 and 1")
    if df["default"].nunique() != 2:
        raise ValueError("Both default classes are required")
    return df
