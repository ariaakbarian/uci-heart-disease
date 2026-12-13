"""Two baseline classifiers for angiographic disease (num > 0).

Cleveland keeps the 13 processed attributes and is scored with stratified
5-fold out-of-fold predictions. The other model uses only fields that are
actually recorded at all four hospitals and is scored by training on three
sites and testing on the held-out site. Imputation is fit inside each
training split. Original archive files are not read except through eda.load.
"""

from pathlib import Path
import sys
from contextlib import redirect_stdout

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from eda import SOURCE_ORDER, _Tee, load, section

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "analysis" / "figures"
SUMMARY_PATH = ROOT / "analysis" / "results" / "model_summary.txt"

# ca and thal are almost entirely missing outside Cleveland.
CLEVELAND_NUM = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
CLEVELAND_CAT = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
# chol is missing for every Swiss row; slope and fbs are missing for most
# Hungarian or Long Beach rows. These four are present enough to compare sites.
SHARED_NUM = ["age", "trestbps", "thalach", "oldpeak"]
SHARED_CAT = ["sex", "cp", "exang", "restecg"]

SEED = 0


def make_pipeline(num_cols, cat_cols, kind: str) -> Pipeline:
    pre = ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                num_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                cat_cols,
            ),
        ]
    )
    if kind == "logistic":
        clf = LogisticRegression(max_iter=2000, solver="lbfgs")
    elif kind == "forest":
        clf = RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=5,
            random_state=SEED,
        )
    else:
        raise ValueError(kind)
    return Pipeline([("pre", pre), ("clf", clf)])


def oof_proba(estimator, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    proba = np.zeros(len(y), dtype=float)
    for train_idx, test_idx in cv.split(X, y):
        model = clone(estimator)
        model.fit(X.iloc[train_idx], y.iloc[train_idx])
        proba[test_idx] = model.predict_proba(X.iloc[test_idx])[:, 1]
    return proba


def metric_row(y, proba) -> dict:
    y = np.asarray(y).astype(int)
    pred = (proba >= 0.5).astype(int)
    positive = int(y.sum())
    negative = int(len(y) - positive)
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    auc = roc_auc_score(y, proba) if positive and negative else np.nan
    prevalence = positive / len(y)
    return {
        "n": len(y),
        "positives": positive,
        "auc": auc,
        "accuracy": (tp + tn) / len(y),
        "majority_accuracy": max(prevalence, 1 - prevalence),
        "sensitivity": tp / positive if positive else np.nan,
        "specificity": tn / negative if negative else np.nan,
    }


def format_row(name: str, row: dict) -> str:
    return (
        f"{name:22}  n={row['n']:3d}  pos={row['positives']:3d}  "
        f"AUC={row['auc']:.3f}  acc={row['accuracy']:.3f}  "
        f"majority={row['majority_accuracy']:.3f}  "
        f"sens={row['sensitivity']:.3f}  spec={row['specificity']:.3f}"
    )


def cleveland_coefficients(pipe: Pipeline, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    fitted = clone(pipe).fit(X, y)
    names = fitted.named_steps["pre"].get_feature_names_out()
    coef = fitted.named_steps["clf"].coef_.ravel()
    table = pd.DataFrame({"feature": names, "coef": coef})
    table["abs_coef"] = table["coef"].abs()
    return table.sort_values("abs_coef", ascending=False).drop(columns="abs_coef")


def run() -> None:
    df = load()
    kinds = ("logistic", "forest")

    section("Cleveland, stratified 5-fold, out of fold")
    print("Threshold for sensitivity and specificity is 0.5.")
    print("majority is the accuracy of always predicting the larger class in that same set.")
    cle = df[df["source"] == "Cleveland"].reset_index(drop=True)
    y_cle = cle["target"]
    X_cle = cle[CLEVELAND_NUM + CLEVELAND_CAT]
    cleveland_proba = {}
    for kind in kinds:
        proba = oof_proba(make_pipeline(CLEVELAND_NUM, CLEVELAND_CAT, kind), X_cle, y_cle)
        cleveland_proba[kind] = proba
        print(format_row(kind, metric_row(y_cle, proba)))

    section("Cleveland logistic coefficients, fit on all 303 rows")
    print("Signs describe the full Cleveland fit. The AUC above does not use this fit.")
    coefs = cleveland_coefficients(
        make_pipeline(CLEVELAND_NUM, CLEVELAND_CAT, "logistic"), X_cle, y_cle
    )
    print(coefs.round(3).to_string(index=False))

    section("Leave-one-hospital-out, shared features only")
    print("Features:", ", ".join(SHARED_NUM + SHARED_CAT))
    print("chol, slope, fbs, ca, and thal are left out. Their missingness follows the hospital.")
    X_shared = df[SHARED_NUM + SHARED_CAT]
    y = df["target"]
    for kind in kinds:
        print(f"\n[{kind}]")
        for held in SOURCE_ORDER:
            train = df["source"] != held
            test = ~train
            model = make_pipeline(SHARED_NUM, SHARED_CAT, kind)
            model.fit(X_shared.loc[train], y.loc[train])
            proba = model.predict_proba(X_shared.loc[test])[:, 1]
            print(format_row(held, metric_row(y.loc[test], proba)))

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    for kind, proba in cleveland_proba.items():
        fpr, tpr, _ = roc_curve(y_cle, proba)
        auc = roc_auc_score(y_cle, proba)
        ax.plot(fpr, tpr, label=f"{kind}  AUC {auc:.3f}")
    ax.plot([0, 1], [0, 1], color="0.6", linestyle="--", label="chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Cleveland out-of-fold ROC")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "roc_cleveland.png", dpi=120)
    plt.close(fig)
    print("\nSaved", (FIG_DIR / "roc_cleveland.png").relative_to(ROOT).as_posix())


def main() -> None:
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_PATH.open("w", encoding="utf-8", newline="\n") as handle:
        with redirect_stdout(_Tee(sys.stdout, handle)):
            run()


if __name__ == "__main__":
    main()
