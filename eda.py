"""EDA helpers: dataset summary, observations, and visualizations."""

from __future__ import annotations

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns


# ---------------------------------------------------------------------------
# 1. Dataset summary
# ---------------------------------------------------------------------------

def dataset_summary(df: pd.DataFrame) -> str:
    """Return a compact text summary of size, columns, missing values, and class balance."""
    target_counts = df["target"].value_counts().rename({0: "real", 1: "fake"})
    target_pct = df["target"].value_counts(normalize=True).rename({0: "real", 1: "fake"}).mul(100).round(1)

    lines = [
        f"Rows: {len(df):,}   Columns: {len(df.columns)}",
        f"Column names: {list(df.columns)}",
        "",
        "Missing values:",
        df.isna().sum().to_string(),
        "",
        "Class balance:",
    ]
    for label in target_counts.index:
        lines.append(f"  {label}: {target_counts[label]:,}  ({target_pct[label]:.1f}%)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 2. Observations about text and labels
# ---------------------------------------------------------------------------

def text_observations(df: pd.DataFrame) -> list[str]:
    """Return a short list of observations about the text content and labels."""
    df = df.copy()
    df["word_count"] = df["text"].str.split().str.len()

    fake = df[df["target"] == 1]
    real = df[df["target"] == 0]

    obs: list[str] = []

    # Class imbalance
    fake_pct = len(fake) / len(df) * 100
    obs.append(
        f"The dataset is imbalanced: {fake_pct:.1f}% fake vs {100 - fake_pct:.1f}% real."
    )

    # Text length
    obs.append(
        f"Fake articles average {fake['word_count'].mean():.0f} words; "
        f"real articles average {real['word_count'].mean():.0f} words "
        f"(median: {fake['word_count'].median():.0f} vs {real['word_count'].median():.0f})."
    )

    # Subject concentration
    if "subject" in df.columns:
        n_subjects = df["subject"].nunique()
        pure_subjects = (
            df.groupby("subject")["target"]
            .apply(lambda s: s.nunique() == 1)
            .sum()
        )
        obs.append(
            f"All {pure_subjects} of {n_subjects} subjects appear in only one class, "
            "making 'subject' a perfect label proxy."
        )

    # Date coverage
    if "date_parsed" in df.columns:
        with_date = df.dropna(subset=["date_parsed"])
        missing_pct = (1 - len(with_date) / len(df)) * 100
        obs.append(
            f"Date range: {with_date['date_parsed'].min().date()} to "
            f"{with_date['date_parsed'].max().date()} "
            f"({missing_pct:.1f}% of rows have no parseable date)."
        )

    return obs


# ---------------------------------------------------------------------------
# 3. Visualizations
# ---------------------------------------------------------------------------

def plot_leaky_terms(leaky_terms: pd.DataFrame, n: int = 15) -> plt.Figure:
    """Diverging horizontal bar chart: fake-dominant terms left, real-dominant right."""
    top_fake = leaky_terms[leaky_terms["dominant_class"] == "fake"].head(n)
    top_real = leaky_terms[leaky_terms["dominant_class"] == "real"].head(n)

    plot_df = pd.concat([
        top_fake.assign(signed_ratio=lambda d: -d["dominance_ratio"]),
        top_real.assign(signed_ratio=lambda d: d["dominance_ratio"]),
    ]).sort_values("signed_ratio")

    fig, ax = plt.subplots(figsize=(10, max(5, len(plot_df) * 0.35)))
    colors = ["#e74c3c" if v < 0 else "#2980b9" for v in plot_df["signed_ratio"]]
    ax.barh(plot_df["term"], plot_df["signed_ratio"], color=colors)
    ax.set_xlabel("← Fake-dominant          Dominance ratio          Real-dominant →")
    ax.set_title(f"Top {n} Leaky Terms per Class (by dominance ratio)")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{abs(x):.2f}"))
    plt.tight_layout()
    return fig


def plot_text_length(df: pd.DataFrame) -> plt.Figure:
    """Overlapping density histograms of word count, fake vs. real."""
    plot_df = df.copy()
    plot_df["word_count"] = plot_df["text"].str.split().str.len()
    plot_df["label"] = plot_df["target"].map({0: "real", 1: "fake"})
    plot_df["word_count"] = plot_df["word_count"].clip(upper=1500)

    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(
        data=plot_df,
        x="word_count",
        hue="label",
        bins=50,
        stat="density",
        common_norm=False,
        alpha=0.45,
        palette={"fake": "#e74c3c", "real": "#2980b9"},
        ax=ax,
    )



    ax.set_title("Text Length Distribution (Fake vs. Real)")
    ax.set_xlabel("Word count per article (clipped at 1 500)")
    ax.set_ylabel("Density")
    plt.tight_layout()
    return fig


def plot_monthly_timeline(df: pd.DataFrame) -> plt.Figure:
    """Monthly article count, one line per class."""
    plot_df = df.dropna(subset=["date_parsed"]).copy()
    plot_df["month"] = plot_df["date_parsed"].dt.to_period("M")
    plot_df["label"] = plot_df["target"].map({0: "real", 1: "fake"})

    monthly = (
        plot_df.groupby(["month", "label"])
        .size()
        .reset_index(name="count")
    )
    monthly["month_dt"] = monthly["month"].dt.to_timestamp()

    fig, ax = plt.subplots(figsize=(11, 5))
    for label, color in [("real", "#2980b9"), ("fake", "#e74c3c")]:
        subset = monthly[monthly["label"] == label]
        ax.plot(subset["month_dt"], subset["count"], marker="o", markersize=4,
                label=label, color=color, linewidth=1.5)
    ax.set_title("Monthly Article Count (Fake vs. Real)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Articles")
    ax.legend()
    fig.autofmt_xdate()
    plt.tight_layout()
    return fig
