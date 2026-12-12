from pathlib import Path
import sys
from contextlib import redirect_stdout

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "uci"
FIG_DIR = ROOT / "analysis" / "figures"
COMBINED_PATH = ROOT / "data" / "combined.csv"
SUMMARY_PATH = ROOT / "analysis" / "results" / "eda_summary.txt"

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]
SOURCES = {
    "Cleveland": "processed.cleveland.data",
    "Hungarian": "processed.hungarian.data",
    "Switzerland": "processed.switzerland.data",
    "LongBeachVA": "processed.va.data",
}
NUMERIC = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
# Recorded at every site, unlike ca and thal.
SITE_CATEGORICAL = ["sex", "cp", "exang"]
SOURCE_ORDER = ["Cleveland", "Hungarian", "LongBeachVA", "Switzerland"]


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def load() -> pd.DataFrame:
    frames = []
    for name, fname in SOURCES.items():
        df = pd.read_csv(
            DATA_DIR / fname,
            header=None,
            names=COLUMNS,
            na_values=["?", "-9", "-9.0"],
        )
        df["source"] = name
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    # 0 is not a real measurement for either of these.
    df.loc[df["chol"] == 0, "chol"] = np.nan
    df.loc[df["trestbps"] == 0, "trestbps"] = np.nan
    df["target"] = (df["num"] > 0).astype(int)
    return df


def section(title: str) -> None:
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def save_fig(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG_DIR / name, dpi=120)
    plt.close(fig)


def run() -> None:
    df = load()
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 30)

    section("Shape per source")
    print(df["source"].value_counts())
    print("Total:", df.shape)

    section("Missing values (%) per source")
    print((df.drop(columns="source").isna().groupby(df["source"]).mean() * 100).round(1).T)

    section("Target distribution (num 0-4) per source")
    print(pd.crosstab(df["source"], df["num"], margins=True))
    section("Binary target (disease present) rate per source")
    print(df.groupby("source")["target"].agg(["count", "mean"]).round(3))

    section("Descriptive stats for numeric features")
    print(df[NUMERIC].describe().round(2).T)

    section("Numeric features by target (mean) + Mann-Whitney p-value")
    rows = []
    for col in NUMERIC:
        a = df.loc[df.target == 0, col].dropna()
        b = df.loc[df.target == 1, col].dropna()
        p = stats.mannwhitneyu(a, b).pvalue
        rows.append((col, a.mean(), b.mean(), p))
    print(pd.DataFrame(rows, columns=["feature", "mean_healthy", "mean_disease", "p_value"]).round(4))

    section("Numeric means by source")
    print(df.groupby("source")[NUMERIC].mean().reindex(SOURCE_ORDER).round(2).T)

    section("Numeric means by source and target")
    print(
        df.groupby(["source", "target"])[NUMERIC]
        .mean()
        .reindex(pd.MultiIndex.from_product([SOURCE_ORDER, [0, 1]], names=["source", "target"]))
        .round(2)
    )

    section("Disease rate by sex, chest pain, and exercise angina within each source")
    for col in SITE_CATEGORICAL:
        sub = df[["source", col, "target"]].dropna()
        rate = (
            sub.groupby(["source", col])["target"]
            .agg(["count", "mean"])
            .reindex(pd.MultiIndex.from_product([SOURCE_ORDER, sorted(sub[col].unique())], names=["source", col]))
            .round(3)
        )
        print(f"\n[{col}]")
        print(rate)

    section("Categorical features: disease rate per level + chi-square p-value")
    for col in CATEGORICAL:
        sub = df[[col, "target"]].dropna()
        ct = pd.crosstab(sub[col], sub["target"])
        p = stats.chi2_contingency(ct)[1]
        rate = sub.groupby(col)["target"].agg(["count", "mean"]).round(3)
        print(f"\n[{col}]  chi2 p={p:.2e}")
        print(rate.T)

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.heatmap(
        df.drop(columns=["source", "num", "target"]).isna().groupby(df["source"]).mean(),
        annot=True, fmt=".0%", cmap="Reds", ax=ax,
    )
    ax.set_title("Missing-value rate per source")
    save_fig(fig, "missing_by_source.png")

    fig, axes = plt.subplots(1, len(NUMERIC), figsize=(20, 4))
    for ax, col in zip(axes, NUMERIC):
        sns.kdeplot(data=df, x=col, hue="target", common_norm=False, fill=True, ax=ax)
    fig.suptitle("Numeric feature distributions by disease status (0=healthy, 1=disease)")
    save_fig(fig, "numeric_by_target.png")

    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for ax, col in zip(axes.flat, CATEGORICAL):
        df.groupby(col)["target"].mean().plot.bar(ax=ax, color="steelblue")
        ax.set_title(f"Disease rate by {col}")
        ax.set_ylim(0, 1)
    save_fig(fig, "categorical_disease_rate.png")

    site_numeric = ["age", "thalach", "oldpeak"]
    fig, axes = plt.subplots(1, len(site_numeric), figsize=(14, 4.5))
    for ax, col in zip(axes, site_numeric):
        sns.boxplot(
            data=df, x="source", y=col, hue="target",
            order=SOURCE_ORDER, hue_order=[0, 1], fliersize=2, ax=ax,
        )
        ax.tick_params(axis="x", rotation=20)
        ax.set_xlabel("")
    fig.suptitle("Age, peak heart rate, and ST depression by hospital and disease status")
    save_fig(fig, "numeric_by_source.png")

    cle = df[df.source == "Cleveland"].drop(columns=["source", "num"])
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(cle.corr(method="spearman"), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Spearman correlation (Cleveland)")
    save_fig(fig, "corr_cleveland.png")

    COMBINED_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(COMBINED_PATH, index=False)
    print("\nSaved figures to", FIG_DIR.relative_to(ROOT).as_posix())
    print("Saved combined table to", COMBINED_PATH.relative_to(ROOT).as_posix())


def main() -> None:
    SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with SUMMARY_PATH.open("w", encoding="utf-8", newline="\n") as handle:
        with redirect_stdout(_Tee(sys.stdout, handle)):
            run()


if __name__ == "__main__":
    main()
