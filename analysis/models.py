"""Classifiers for angiographic disease (num > 0), compared on one protocol.

Cleveland keeps the 13 processed attributes. Every model is scored with the
same stratified 5-fold out-of-fold predictions. The cross-hospital check uses
only fields recorded at all four sites and holds out one hospital at a time.
Imputation is fit inside each training split. The soft vote is the mean of
the logistic, forest, and boosting probabilities from those same splits.
Original archive files are not read except through eda.load.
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
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from eda import SOURCE_ORDER, _Tee, load, section

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "analysis" / "figures"
SUMMARY_PATH = ROOT / "analysis" / "results" / "model_summary.txt"

# ca and thal are almost entirely missing outside Cleveland.
CLEVELAND_NUM = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
CLEVELAND_CAT = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]
# chol is missing for every Swiss row; slope and fbs are missing for most
# Hungarian or Long Beach rows.
SHARED_NUM = ["age", "trestbps", "thalach", "oldpeak"]
SHARED_CAT = ["sex", "cp", "exang", "restecg"]

SEED = 0
VOTE_MEMBERS = ("logistic", "forest", "hist_boosting")
ROC_NAMES = ("logistic", "forest", "hist_boosting", "soft_vote")


def make_estimators() -> list[tuple[str, object]]:
    return [
        ("logistic", LogisticRegression(max_iter=2000, solver="lbfgs")),
        ("lda", LinearDiscriminantAnalysis(solver="svd")),
        ("knn", KNeighborsClassifier(n_neighbors=15, weights="distance")),
        ("gaussian_nb", GaussianNB()),
        (
            "tree",
            DecisionTreeClassifier(max_depth=3, min_samples_leaf=15, random_state=SEED),
        ),
        (
            "forest",
            RandomForestClassifier(
                n_estimators=300,
                min_samples_leaf=5,
                random_state=SEED,
            ),
        ),
        (
            "hist_boosting",
            HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.08,
                max_depth=3,
                random_state=SEED,
            ),
        ),
        (
            "svc_rbf",
            CalibratedClassifierCV(
                SVC(kernel="rbf", random_state=SEED),
                ensemble=False,
            ),
        ),
        (
            "neural_net",
            MLPClassifier(
                hidden_layer_sizes=(32, 16),
                activation="relu",
                solver="adam",
                alpha=1e-4,
                early_stopping=True,
                validation_fraction=0.15,
                n_iter_no_change=20,
                max_iter=2000,
                random_state=SEED,
            ),
        ),
    ]


def make_pipeline(num_cols, cat_cols, estimator) -> Pipeline:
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
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            ),
        ]
    )
    return Pipeline([("pre", pre), ("clf", estimator)])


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
        f"{name:16}  n={row['n']:3d}  pos={row['positives']:3d}  "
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


def pipelines(num_cols, cat_cols) -> dict[str, Pipeline]:
    return {
        name: make_pipeline(num_cols, cat_cols, estimator)
        for name, estimator in make_estimators()
    }


def add_vote(probas: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    out = dict(probas)
    out["soft_vote"] = np.mean([probas[name] for name in VOTE_MEMBERS], axis=0)
    return out


def run() -> None:
    df = load()
    cle = df[df["source"] == "Cleveland"].reset_index(drop=True)
    y_cle = cle["target"]
    X_cle = cle[CLEVELAND_NUM + CLEVELAND_CAT]

    section("Cleveland, stratified 5-fold, out of fold")
    print("Same folds for every model. Threshold for sensitivity and specificity is 0.5.")
    print("majority is the accuracy of always predicting the larger class in that same set.")
    print("soft_vote is the mean probability of logistic, forest, and hist_boosting.")
    print("neural_net is a feedforward network: 32 ReLU units, then 16, trained with Adam.")
    print("Early stopping uses 15% of each training split and does not see the test rows.")
    print("Settings are fixed. This is a comparison, not a search over hyperparameters.")
    cleveland_proba = {}
    for name, pipe in pipelines(CLEVELAND_NUM, CLEVELAND_CAT).items():
        cleveland_proba[name] = oof_proba(pipe, X_cle, y_cle)
    cleveland_proba = add_vote(cleveland_proba)
    cleveland_rows = []
    for name, proba in cleveland_proba.items():
        row = metric_row(y_cle, proba)
        row["model"] = name
        cleveland_rows.append(row)
    order = sorted(cleveland_rows, key=lambda row: row["auc"], reverse=True)
    for row in order:
        print(format_row(row["model"], row))

    section("Cleveland logistic coefficients, fit on all 303 rows")
    print("Signs describe the full Cleveland fit. The AUC above does not use this fit.")
    coefs = cleveland_coefficients(
        make_pipeline(CLEVELAND_NUM, CLEVELAND_CAT, LogisticRegression(max_iter=2000, solver="lbfgs")),
        X_cle,
        y_cle,
    )
    print(coefs.round(3).to_string(index=False))

    section("Leave-one-hospital-out, shared features only")
    print("Features:", ", ".join(SHARED_NUM + SHARED_CAT))
    print("chol, slope, fbs, ca, and thal are left out. Their missingness follows the hospital.")
    print("mean_auc is the unweighted mean of the four held-out AUCs, not a pooled AUC.")
    X_shared = df[SHARED_NUM + SHARED_CAT]
    y = df["target"]
    site_proba = {name: {} for name in list(pipelines(SHARED_NUM, SHARED_CAT)) + ["soft_vote"]}
    for held in SOURCE_ORDER:
        train = df["source"] != held
        test = ~train
        held_proba = {}
        for name, pipe in pipelines(SHARED_NUM, SHARED_CAT).items():
            model = clone(pipe)
            model.fit(X_shared.loc[train], y.loc[train])
            held_proba[name] = model.predict_proba(X_shared.loc[test])[:, 1]
        held_proba = add_vote(held_proba)
        for name, proba in held_proba.items():
            site_proba[name][held] = proba

    loso_lines = []
    for name, by_site in site_proba.items():
        aucs = []
        parts = [f"{name:16}"]
        for held in SOURCE_ORDER:
            row = metric_row(y.loc[df["source"] == held], by_site[held])
            aucs.append(row["auc"])
            parts.append(f"{held} AUC={row['auc']:.3f} acc={row['accuracy']:.3f}")
        mean_auc = float(np.mean(aucs))
        parts.append(f"mean_auc={mean_auc:.3f}")
        loso_lines.append((mean_auc, "  ".join(parts)))
    for _, line in sorted(loso_lines, reverse=True):
        print(line)

    section("Leave-one-hospital-out detail")
    for name in [row["model"] for row in order]:
        print(f"\n[{name}]")
        for held in SOURCE_ORDER:
            print(format_row(held, metric_row(y.loc[df["source"] == held], site_proba[name][held])))

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    for name in ROC_NAMES:
        proba = cleveland_proba[name]
        fpr, tpr, _ = roc_curve(y_cle, proba)
        auc = roc_auc_score(y_cle, proba)
        ax.plot(fpr, tpr, label=f"{name}  AUC {auc:.3f}")
    ax.plot([0, 1], [0, 1], color="0.6", linestyle="--", label="chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Cleveland out-of-fold ROC")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "roc_cleveland.png", dpi=120)
    plt.close(fig)

    ranked = sorted(cleveland_rows, key=lambda row: row["auc"])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh([row["model"] for row in ranked], [row["auc"] for row in ranked], color="steelblue")
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("Out-of-fold ROC AUC")
    ax.set_title("Cleveland, same 5 folds, 303 rows")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "model_auc_cleveland.png", dpi=120)
    plt.close(fig)

    heat_names = [row["model"] for row in order]
    heat = np.array(
        [
            [roc_auc_score(y.loc[df["source"] == held], site_proba[name][held]) for held in SOURCE_ORDER]
            for name in heat_names
        ]
    )
    fig, ax = plt.subplots(figsize=(8, 5.5))
    image = ax.imshow(heat, vmin=0.5, vmax=1.0, cmap="Blues")
    ax.set_xticks(range(len(SOURCE_ORDER)), SOURCE_ORDER, rotation=20)
    ax.set_yticks(range(len(heat_names)), heat_names)
    ax.set_title("Held-out hospital ROC AUC, shared features")
    for i in range(heat.shape[0]):
        for j in range(heat.shape[1]):
            ax.text(j, i, f"{heat[i, j]:.2f}", ha="center", va="center", color="black")
    fig.colorbar(image, ax=ax, label="ROC AUC")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "model_auc_by_site.png", dpi=120)
    plt.close(fig)
    print("\nSaved analysis/figures/roc_cleveland.png")
    print("Saved analysis/figures/model_auc_cleveland.png")
    print("Saved analysis/figures/model_auc_by_site.png")


def main() -> None:
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_PATH.open("w", encoding="utf-8", newline="\n") as handle:
        with redirect_stdout(_Tee(sys.stdout, handle)):
            run()


if __name__ == "__main__":
    main()
