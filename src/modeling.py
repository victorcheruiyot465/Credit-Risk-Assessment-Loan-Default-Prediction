from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from sklearn.model_selection import train_test_split

def train_evaluate(df, seed=42):
    X, y = df.drop(columns="default"), df["default"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=seed, stratify=y)
    prep = ColumnTransformer([("num", Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler())]), list(X.columns))])
    models = {
        "logistic_regression": LogisticRegression(class_weight="balanced", max_iter=1500),
        "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=4,
            class_weight="balanced_subsample", random_state=seed, n_jobs=-1)
    }
    fitted, rows = {}, []
    for name, estimator in models.items():
        pipe = Pipeline([("prep", prep), ("model", estimator)])
        pipe.fit(X_train, y_train)
        prob = pipe.predict_proba(X_test)[:, 1]
        pred = (prob >= 0.5).astype(int)
        rows.append({"model": name, "roc_auc": roc_auc_score(y_test, prob),
            "precision": precision_score(y_test, pred, zero_division=0),
            "recall": recall_score(y_test, pred, zero_division=0),
            "f1": f1_score(y_test, pred, zero_division=0),
            "tn_fp_fn_tp": confusion_matrix(y_test, pred).ravel().tolist()})
        fitted[name] = pipe
    return fitted, rows, X_test, y_test
