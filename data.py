"""Data loading, leakage analysis, deduplication, and splitting."""

from __future__ import annotations

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
FAKE_PATH = BASE_DIR / "Fake.csv"
TRUE_PATH = BASE_DIR / "True.csv"
UNIFIED_OUTPUT_PATH = BASE_DIR / "news_unified.csv"
DEDUPED_OUTPUT_PATH = BASE_DIR / "news_unified_deduplicated.csv"

RANDOM_STATE = 42
TEXT_COLUMNS = ("title", "text", "subject", "date")


# ---------------------------------------------------------------------------
# 1. Load & Unify
# ---------------------------------------------------------------------------

def load_and_unify(
    fake_path: Path = FAKE_PATH,
    true_path: Path = TRUE_PATH,
) -> pd.DataFrame:
    """Load Fake.csv and True.csv, assign target labels, return unified DataFrame.

    target: 1 = fake, 0 = real.
    """
    fake = pd.read_csv(fake_path)
    fake["target"] = 1

    true = pd.read_csv(true_path)
    true["target"] = 0

    unified = pd.concat([fake, true], ignore_index=True)

    for col in TEXT_COLUMNS:
        if col in unified.columns:
            unified[col] = (
                unified[col]
                .fillna("")
                .astype(str)
                .str.replace(r"\s+", " ", regex=True)
                .str.strip()
            )

    # Drop rows where both title and text are empty (Fake.csv has ~3000 empty
    # trailing rows that would otherwise be mislabelled as fake).
    empty_mask = (unified["title"] == "") & (unified["text"] == "")
    unified = unified.loc[~empty_mask].reset_index(drop=True)

    unified["date_parsed"] = pd.to_datetime(unified["date"], errors="coerce")
    unified.insert(0, "row_id", range(1, len(unified) + 1))
    return unified


# ---------------------------------------------------------------------------
# 2. Analyze leakage risks
# ---------------------------------------------------------------------------

def analyze_leakage(df: pd.DataFrame) -> dict:
    """Identify features that trivially reveal the target label.

    Returns a dict with:
      - subject_by_target: fake-rate and count per subject
      - pure_leak_subjects: subjects that map to a single class
      - year_by_target: crosstab of year vs target
      - leaky_terms: top terms that appear almost exclusively in one class
    """
    results: dict[str, object] = {}

    # -- Subject leakage --
    if "subject" in df.columns:
        subject_stats = df.groupby("subject")["target"].agg(["mean", "count"])
        subject_stats.columns = ["fake_rate", "count"]
        subject_stats = subject_stats.sort_values("fake_rate", ascending=False)
        results["subject_by_target"] = subject_stats
        results["pure_leak_subjects"] = subject_stats[
            subject_stats["fake_rate"].isin([0.0, 1.0])
        ]

    # -- Year leakage --
    if "date_parsed" in df.columns:
        with_year = df.dropna(subset=["date_parsed"]).copy()
        with_year["year"] = with_year["date_parsed"].dt.year
        year_cross = pd.crosstab(with_year["year"], with_year["target"])
        year_cross.columns = ["real", "fake"]
        results["year_by_target"] = year_cross

    # -- Term-frequency leakage --
    if "text" in df.columns:
        vectorizer = CountVectorizer(max_features=5_000, stop_words="english")
        counts = vectorizer.fit_transform(df["text"])
        vocab = vectorizer.get_feature_names_out()

        fake_mask = df["target"].values == 1
        fake_freq = np.asarray(counts[fake_mask].sum(axis=0)).ravel()
        real_freq = np.asarray(counts[~fake_mask].sum(axis=0)).ravel()
        total_freq = fake_freq + real_freq

        # Keep only terms with >=50 total occurrences (filter rare terms)
        keep_mask = total_freq >= 50
        kept_idx = np.where(keep_mask)[0]
        dominant_ratio = np.maximum(fake_freq[kept_idx], real_freq[kept_idx]) / total_freq[kept_idx]

        # Build a DataFrame of ALL frequent terms, ranked by dominance ratio
        order = np.argsort(-dominant_ratio)
        leaky_rows = [
            {
                "term": vocab[kept_idx[i]],
                "fake_count": int(fake_freq[kept_idx[i]]),
                "real_count": int(real_freq[kept_idx[i]]),
                "total": int(total_freq[kept_idx[i]]),
                "dominant_class": "fake" if fake_freq[kept_idx[i]] > real_freq[kept_idx[i]] else "real",
                "dominance_ratio": round(float(dominant_ratio[i]), 4),
            }
            for i in order
        ]
        results["leaky_terms"] = pd.DataFrame(leaky_rows)

    return results


# ---------------------------------------------------------------------------
# 3. Deduplicate
# ---------------------------------------------------------------------------

def _content_hash(title: str, text: str) -> str:
    return sha256(f"{title}\n{text}".encode("utf-8")).hexdigest()


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Remove exact-duplicate articles based on a SHA-256 hash of title + text."""
    df = df.copy()
    df["content_hash"] = [
        _content_hash(t, x) for t, x in zip(df["title"], df["text"])
    ]
    df = df.drop_duplicates(subset=["content_hash"], keep="first").reset_index(drop=True)
    df["row_id"] = range(1, len(df) + 1)
    return df


# ---------------------------------------------------------------------------
# 4. Split data
# ---------------------------------------------------------------------------

def split_data(
    df: pd.DataFrame,
    test_size: float = 0.15,
    val_size: float = 0.15,
    random_state: int = RANDOM_STATE,
) -> dict[str, pd.DataFrame]:
    """Stratified train / val / test split.

    Returns dict with keys ``'train'``, ``'val'``, ``'test'``.
    """
    holdout_fraction = test_size + val_size
    train_df, temp_df = train_test_split(
        df,
        test_size=holdout_fraction,
        stratify=df["target"],
        random_state=random_state,
    )
    relative_test = test_size / holdout_fraction
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test,
        stratify=temp_df["target"],
        random_state=random_state,
    )
    return {
        "train": train_df.reset_index(drop=True),
        "val": val_df.reset_index(drop=True),
        "test": test_df.reset_index(drop=True),
    }


# ---------------------------------------------------------------------------
# Convenience loaders (used by baseline, embedding_model, agentic_model, plot)
# ---------------------------------------------------------------------------

def load_unified_dataset(dataset_path: Path | None = None) -> pd.DataFrame:
    path = dataset_path or UNIFIED_OUTPUT_PATH
    dataset = pd.read_csv(path, parse_dates=["date_parsed"])
    for col in ("title", "text"):
        dataset[col] = dataset[col].fillna("")
    dataset["subject"] = dataset["subject"].fillna("unknown")
    return dataset


def load_modeling_dataset(dataset_path: Path | None = None) -> pd.DataFrame:
    dataset = load_unified_dataset(dataset_path or DEDUPED_OUTPUT_PATH)
    dataset["combined_text"] = (dataset["title"] + " " + dataset["text"]).str.strip()
    dataset = dataset.loc[dataset["combined_text"] != ""].copy()
    return dataset