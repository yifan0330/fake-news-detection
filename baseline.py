"""Baseline model training and artifact export."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from data import DEDUPED_OUTPUT_PATH
from data import load_modeling_dataset
from eval import RANDOM_STATE


BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "baseline_artifacts"
MODEL_PATH = ARTIFACT_DIR / "fake_news_baseline.joblib"
FEATURES_PATH = ARTIFACT_DIR / "top_features.json"


FEATURE_POLICY = {
    "included": ["title", "text"],
    "excluded": [
        "subject",
        "source_file",
        "content_hash",
        "is_exact_duplicate",
        "duplicate_count",
        "date",
        "date_parsed",
    ],
}


def build_baseline_pipeline(random_state: int = RANDOM_STATE) -> Pipeline:
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    min_df=3,
                    max_df=0.95,
                    max_features=50000,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    solver="liblinear",
                    random_state=random_state,
                ),
            ),
        ]
    )


def build_leakage_stop_words(leaky_terms: pd.DataFrame, threshold: float = 0.95) -> list[str]:
    """Extract terms with dominance_ratio above *threshold* as stop words."""
    mask = leaky_terms["dominance_ratio"] >= threshold
    return leaky_terms.loc[mask, "term"].tolist()


def build_cleaned_baseline_pipeline(
    leaky_stop_words: list[str],
    random_state: int = RANDOM_STATE,
) -> Pipeline:
    """Same architecture as the standard baseline but with leakage-aware stop words."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    min_df=3,
                    max_df=0.95,
                    max_features=50000,
                    sublinear_tf=True,
                    stop_words=leaky_stop_words,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    solver="liblinear",
                    random_state=random_state,
                ),
            ),
        ]
    )


def get_top_features(pipeline: Pipeline, top_k: int = 20) -> dict[str, list[dict[str, float]]]:
    vectorizer: TfidfVectorizer = pipeline.named_steps["tfidf"]
    classifier: LogisticRegression = pipeline.named_steps["classifier"]

    feature_names = np.asarray(vectorizer.get_feature_names_out())
    coefficients = classifier.coef_[0]
    top_positive_indices = np.argsort(coefficients)[-top_k:][::-1]
    top_negative_indices = np.argsort(coefficients)[:top_k]

    return {
        "top_fake_indicators": [
            {"feature": str(feature_names[index]), "weight": float(coefficients[index])}
            for index in top_positive_indices
        ],
        "top_true_indicators": [
            {"feature": str(feature_names[index]), "weight": float(coefficients[index])}
            for index in top_negative_indices
        ],
    }


def save_baseline_artifacts(
    final_pipeline: Pipeline,
    top_features: dict[str, list[dict[str, float]]],
    dataset_rows: int,
    dataset_path: Path,
) -> None:
    ARTIFACT_DIR.mkdir(exist_ok=True)
    joblib.dump(
        {
            "model": final_pipeline,
            "metadata": {
                "dataset_path": dataset_path.name,
                "training_rows": dataset_rows,
                "feature_policy": "text_only",
            },
        },
        MODEL_PATH,
    )
    FEATURES_PATH.write_text(json.dumps(top_features, indent=2), encoding="utf-8")


def run_baseline_training(dataset_path: Path | None = None) -> dict[str, object]:
    resolved_dataset_path = dataset_path or DEDUPED_OUTPUT_PATH
    dataset = load_modeling_dataset(resolved_dataset_path)
    final_pipeline = build_baseline_pipeline()
    final_pipeline.fit(dataset["combined_text"], dataset["target"])
    top_features = get_top_features(final_pipeline)
    save_baseline_artifacts(
        final_pipeline=final_pipeline,
        top_features=top_features,
        dataset_rows=int(len(dataset)),
        dataset_path=resolved_dataset_path,
    )

    return {
        "dataset_rows": len(dataset),
        "model": final_pipeline,
        "model_path": MODEL_PATH,
        "features_path": FEATURES_PATH,
        "dataset_path": resolved_dataset_path,
        "feature_policy": FEATURE_POLICY,
    }


def main() -> None:
    results = run_baseline_training()
    print(f"Loaded {results['dataset_rows']:,} rows from {DEDUPED_OUTPUT_PATH.name}")
    print()
    print(f"Saved model artifact to: {results['model_path'].name}")
    print(f"Saved top features to: {results['features_path'].name}")


if __name__ == "__main__":
    main()