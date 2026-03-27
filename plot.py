"""Visualization and EDA helpers."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from data import UNIFIED_OUTPUT_PATH
from data import load_unified_dataset


BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "eda_outputs"


def prepare_eda_dataset(dataset_path: Path | None = None) -> pd.DataFrame:
    dataset = load_unified_dataset(dataset_path or UNIFIED_OUTPUT_PATH)
    dataset["text_word_count"] = dataset["text"].str.split().str.len()
    dataset["title_word_count"] = dataset["title"].str.split().str.len()
    return dataset


def summarize_dataset(dataset: pd.DataFrame) -> str:
    lines = [
        "=== Dataset Summary ===",
        f"Rows: {len(dataset):,}",
        f"Columns ({len(dataset.columns)}): {list(dataset.columns)}",
        "",
        "Missing values:",
        dataset.isna().sum().to_string(),
        "",
        "Class balance:",
        dataset["target_label"].value_counts().to_string(),
    ]
    return "\n".join(lines)


def build_observations(dataset: pd.DataFrame) -> list[str]:
    class_share = dataset["target_label"].value_counts(normalize=True).mul(100).round(1)
    fake_text = dataset.loc[dataset["target_label"] == "fake", "text_word_count"]
    true_text = dataset.loc[dataset["target_label"] == "true", "text_word_count"]
    duplicate_rate = dataset["is_exact_duplicate"].mean() * 100
    subject_counts = dataset["subject"].value_counts()

    return [
        (
            "The labels are imbalanced: true articles account for "
            f"{class_share.get('true', 0):.1f}% of the dataset, while fake articles account for "
            f"{class_share.get('fake', 0):.1f}%."
        ),
        (
            "Fake articles are longer on average in this corpus: "
            f"mean fake text length is {fake_text.mean():.1f} words versus {true_text.mean():.1f} words for true articles."
        ),
        (
            "Subjects are strongly tied to the labels: fake rows are concentrated in 'News', "
            "while true rows are concentrated in 'politicsNews' and 'worldnews', which could become a shortcut feature."
        ),
        (
            f"Exact-duplicate participation is {duplicate_rate:.1f}% of rows, so deduplication should happen before model splitting."
        ),
        (
            "The subject distribution is very concentrated: the top categories are "
            f"{', '.join(f'{subject} ({count:,})' for subject, count in subject_counts.head(3).items())}."
        ),
    ]


def format_observations(observations: list[str]) -> str:
    lines = ["=== Observations ==="]
    lines.extend(f"{index}. {observation}" for index, observation in enumerate(observations, start=1))
    return "\n".join(lines)


def save_class_balance_plot(dataset: pd.DataFrame, output_dir: Path = OUTPUT_DIR) -> Path:
    figure_path = output_dir / "class_balance.png"
    plt.figure(figsize=(8, 5))
    axis = sns.countplot(data=dataset, x="target_label", hue="target_label", palette="Set2", legend=False)
    axis.set_title("Class Balance")
    axis.set_xlabel("Label")
    axis.set_ylabel("Article Count")
    for container in axis.containers:
        axis.bar_label(container, fmt="%.0f", padding=3)
    plt.tight_layout()
    plt.savefig(figure_path, dpi=200)
    plt.close()
    return figure_path


def save_text_length_plot(dataset: pd.DataFrame, output_dir: Path = OUTPUT_DIR) -> Path:
    figure_path = output_dir / "text_length_by_label.png"
    plot_frame = dataset.loc[:, ["target_label", "text_word_count"]].copy()
    plot_frame["text_word_count"] = plot_frame["text_word_count"].clip(upper=1500)
    plt.figure(figsize=(9, 5))
    sns.histplot(
        data=plot_frame,
        x="text_word_count",
        hue="target_label",
        bins=40,
        stat="density",
        common_norm=False,
        alpha=0.45,
    )
    plt.title("Text Length Distribution by Label")
    plt.xlabel("Word count per article (clipped at 1500)")
    plt.ylabel("Density")
    plt.tight_layout()
    plt.savefig(figure_path, dpi=200)
    plt.close()
    return figure_path


def save_subject_plot(dataset: pd.DataFrame, output_dir: Path = OUTPUT_DIR) -> Path:
    figure_path = output_dir / "subject_by_label.png"
    subject_counts = dataset.groupby(["subject", "target_label"]).size().reset_index(name="count")
    ordered_subjects = dataset["subject"].value_counts().head(10).index
    plot_frame = subject_counts.loc[subject_counts["subject"].isin(ordered_subjects)].copy()
    plt.figure(figsize=(10, 6))
    sns.barplot(data=plot_frame, x="count", y="subject", hue="target_label", orient="h")
    plt.title("Top Subjects by Label")
    plt.xlabel("Article count")
    plt.ylabel("Subject")
    plt.tight_layout()
    plt.savefig(figure_path, dpi=200)
    plt.close()
    return figure_path


def run_eda(dataset_path: Path | None = None, output_dir: Path = OUTPUT_DIR) -> dict[str, object]:
    output_dir.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid")
    dataset = prepare_eda_dataset(dataset_path)
    observations = build_observations(dataset)
    chart_paths = [
        save_class_balance_plot(dataset, output_dir=output_dir),
        save_text_length_plot(dataset, output_dir=output_dir),
        save_subject_plot(dataset, output_dir=output_dir),
    ]
    return {
        "dataset": dataset,
        "summary": summarize_dataset(dataset),
        "observations": observations,
        "charts": chart_paths,
    }


def main() -> None:
    if not UNIFIED_OUTPUT_PATH.exists():
        raise SystemExit(
            "news_unified.csv was not found. Run data preparation before running EDA."
        )

    results = run_eda()
    print(results["summary"])
    print()
    print(format_observations(results["observations"]))
    print()
    print("=== Saved Visualizations ===")
    for chart_path in results["charts"]:
        print(chart_path.name)


if __name__ == "__main__":
    main()