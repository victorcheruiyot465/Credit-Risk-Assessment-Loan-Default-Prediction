# Credit Risk Assessment and Loan Default Prediction

A reproducible demonstration of borrower-level credit-risk modelling using Python, Pandas and scikit-learn.

## What it does
- Loads a user-supplied loan CSV or generates clearly labelled synthetic example data.
- Validates required fields and prepares borrower/loan predictors.
- Trains a logistic-regression baseline and a random-forest challenger.
- Evaluates discrimination and classification performance with ROC-AUC, precision, recall, F1 and a confusion matrix.
- Exports scored applications and model metrics.

## Quick start
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
python -m src.run
pytest -q
```

To use your own data, provide a CSV with `loan_amount`, `annual_income`, `credit_score`, `debt_to_income`, `employment_years`, `prior_delinquencies`, and `default`. Set `LOAN_DATA` to its path:
```bash
LOAN_DATA=data/your_loans.csv python -m src.run
```
`default` must be 0/1. Remove direct identifiers before modelling.

## Repository layout
- `src/data.py` — synthetic sample data and validation
- `src/modeling.py` — preprocessing, model fitting and evaluation
- `src/run.py` — end-to-end workflow
- `tests/` — basic data validation tests

## Important limitations
The built-in data is synthetic and is only for demonstrating a workflow. It is not evidence of real lending performance and must not be used for credit decisions. A production model requires representative, lawfully obtained data, leakage checks, calibration, fairness and adverse-impact assessment, explainability, governance, human review and ongoing monitoring. The threshold in this demo is illustrative.


## Interactive dashboard

Start the local dashboard with `streamlit run app.py` after installing `requirements.txt`. The dashboard uses the existing project workflow and clearly labels sample data and model limitations.
