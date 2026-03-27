"""Embedding-based models using OpenAI embeddings plus pluggable classifiers."""

from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
from catboost import CatBoostClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB

from client import AZURE_OPENAI_EMBEDDING_DEPLOYMENT
from client import get_embeddings
from data import DEDUPED_OUTPUT_PATH
from data import load_modeling_dataset
from eval import RANDOM_STATE
from eval import run_feature_evaluation_pipeline


BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "embedding_artifacts"
MODEL_PATH = ARTIFACT_DIR / "embedding_logreg.joblib"
CACHE_PATH = ARTIFACT_DIR / "embedding_cache.joblib"
EMBEDDING_MATRIX_PATH = ARTIFACT_DIR / "full_dataset_embeddings.joblib"
METADATA_PATH = ARTIFACT_DIR / "embedding_metadata.json"
DEFAULT_BATCH_SIZE = 16


FEATURE_POLICY = {
    "included": ["title", "text", "openai_embedding(combined_text_truncated)"],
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


def build_logistic_classifier(random_state: int = RANDOM_STATE) -> LogisticRegression:
    return LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        solver="liblinear",
        random_state=random_state,
    )


def build_naive_bayes_classifier(**_kwargs) -> GaussianNB:
    return GaussianNB()


def build_random_forest_classifier(random_state: int = RANDOM_STATE) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        n_jobs=-1,
        random_state=random_state,
    )


def build_catboost_classifier(random_state: int = RANDOM_STATE) -> CatBoostClassifier:
    return CatBoostClassifier(
        iterations=500,
        learning_rate=0.05,
        depth=6,
        auto_class_weights="Balanced",
        random_seed=random_state,
        verbose=0,
    )


# Keep backward-compatible alias
build_embedding_classifier = build_logistic_classifier


EMBEDDING_CLASSIFIERS: dict[str, Callable] = {
    "logistic": build_logistic_classifier,
    "naive-bayes": build_naive_bayes_classifier,
    "random-forest": build_random_forest_classifier,
    "catboost": build_catboost_classifier,
}


def truncate_for_embedding(text: str, max_characters: int = 8000) -> str:
    return text[:max_characters]


def build_embedding_inputs(dataset) -> list[str]:
    texts: list[str] = []
    for row in dataset.itertuples(index=False):
        combined_text = f"{row.title}\n\n{row.text}".strip()
        texts.append(truncate_for_embedding(combined_text))
    return texts


def build_dataset_signature(content_hashes) -> str:
    joined = "\n".join(str(content_hash) for content_hash in content_hashes)
    return sha256(joined.encode("utf-8")).hexdigest()


def load_embedding_cache(cache_path: Path = CACHE_PATH) -> dict[str, object]:
    if not cache_path.exists():
        return {"embedding_deployment": AZURE_OPENAI_EMBEDDING_DEPLOYMENT, "embeddings": {}}

    cache = joblib.load(cache_path)
    if cache.get("embedding_deployment") != AZURE_OPENAI_EMBEDDING_DEPLOYMENT:
        return {"embedding_deployment": AZURE_OPENAI_EMBEDDING_DEPLOYMENT, "embeddings": {}}
    return cache


def save_embedding_cache(cache: dict[str, object], cache_path: Path = CACHE_PATH) -> None:
    cache_path.parent.mkdir(exist_ok=True)
    joblib.dump(cache, cache_path)


def load_saved_embedding_matrix(embedding_path: Path = EMBEDDING_MATRIX_PATH) -> dict[str, object] | None:
    if not embedding_path.exists():
        return None
    return joblib.load(embedding_path)


def save_embedding_matrix(
    features: np.ndarray,
    dataset_path: Path,
    dataset_signature: str,
    embedding_path: Path = EMBEDDING_MATRIX_PATH,
) -> None:
    embedding_path.parent.mkdir(exist_ok=True)
    joblib.dump(
        {
            "features": features.astype(np.float32),
            "metadata": {
                "dataset_path": dataset_path.name,
                "dataset_signature": dataset_signature,
                "embedding_deployment": AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
                "rows": int(features.shape[0]),
                "dimensions": int(features.shape[1]),
            },
        },
        embedding_path,
    )


def get_or_create_embeddings(
    dataset,
    cache_path: Path = CACHE_PATH,
    embedding_path: Path = EMBEDDING_MATRIX_PATH,
    dataset_path: Path = DEDUPED_OUTPUT_PATH,
    batch_size: int = DEFAULT_BATCH_SIZE,
    show_progress: bool = False,
) -> tuple[np.ndarray, bool]:
    dataset_signature = build_dataset_signature(dataset["content_hash"])
    saved_matrix = load_saved_embedding_matrix(embedding_path)
    if saved_matrix is not None:
        metadata = saved_matrix.get("metadata", {})
        if (
            metadata.get("embedding_deployment") == AZURE_OPENAI_EMBEDDING_DEPLOYMENT
            and metadata.get("dataset_signature") == dataset_signature
            and metadata.get("dataset_path") == dataset_path.name
        ):
            return np.asarray(saved_matrix["features"], dtype=np.float32), False

    cache = load_embedding_cache(cache_path)
    embedding_lookup: dict[str, list[float]] = cache["embeddings"]
    unique_rows = dataset.loc[:, ["content_hash", "title", "text"]].drop_duplicates(subset=["content_hash"])
    unique_rows = unique_rows.reset_index(drop=True)

    missing_rows = unique_rows.loc[~unique_rows["content_hash"].isin(embedding_lookup.keys())].copy()
    api_called = False
    if not missing_rows.empty:
        missing_inputs = build_embedding_inputs(missing_rows)
        missing_embeddings = get_embeddings(
            missing_inputs,
            batch_size=batch_size,
            show_progress=show_progress,
            progress_desc="Generating embeddings",
        )
        for content_hash, embedding in zip(missing_rows["content_hash"], missing_embeddings, strict=False):
            embedding_lookup[str(content_hash)] = embedding
        api_called = True

        cache = {
            "embedding_deployment": AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
            "embeddings": embedding_lookup,
        }
        save_embedding_cache(cache, cache_path)

    matrix = np.asarray([embedding_lookup[str(content_hash)] for content_hash in dataset["content_hash"]], dtype=np.float32)
    save_embedding_matrix(matrix, dataset_path=dataset_path, dataset_signature=dataset_signature, embedding_path=embedding_path)
    return matrix, api_called


def save_embedding_artifacts(
    model: LogisticRegression,
    dataset_path: Path,
    dataset_rows: int,
    cache_path: Path,
    embedding_path: Path,
) -> None:
    ARTIFACT_DIR.mkdir(exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "metadata": {
                "dataset_path": dataset_path.name,
                "training_rows": dataset_rows,
                "embedding_deployment": AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
                "cache_path": cache_path.name,
                "embedding_path": embedding_path.name,
            },
        },
        MODEL_PATH,
    )
    METADATA_PATH.write_text(
        json.dumps(
            {
                "dataset_path": dataset_path.name,
                "training_rows": dataset_rows,
                "embedding_deployment": AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
                "cache_path": cache_path.name,
                "embedding_path": embedding_path.name,
                "feature_policy": FEATURE_POLICY,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def run_embedding_model(
    classifier_name: str = "logistic",
    dataset_path: Path | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    show_progress: bool = False,
) -> dict[str, object]:
    classifier_builder = EMBEDDING_CLASSIFIERS[classifier_name]
    model_label = f"embedding_{classifier_name.replace('-', '_')}"

    resolved_dataset_path = dataset_path or DEDUPED_OUTPUT_PATH
    dataset = load_modeling_dataset(resolved_dataset_path).reset_index(drop=True)
    features, api_called = get_or_create_embeddings(
        dataset,
        cache_path=CACHE_PATH,
        embedding_path=EMBEDDING_MATRIX_PATH,
        dataset_path=resolved_dataset_path,
        batch_size=batch_size,
        show_progress=show_progress,
    )

    model = classifier_builder()
    model.fit(features, dataset["target"])
    save_embedding_artifacts(model, resolved_dataset_path, len(dataset), CACHE_PATH, EMBEDDING_MATRIX_PATH)

    evaluation_results = run_feature_evaluation_pipeline(
        model_builder=classifier_builder,
        model_name=model_label,
        dataset=dataset,
        features=features,
        dataset_path=resolved_dataset_path,
        feature_policy=FEATURE_POLICY,
    )

    return {
        "dataset_rows": len(dataset),
        "dataset": dataset,
        "features": features,
        "model": model,
        "classifier_name": classifier_name,
        "model_path": MODEL_PATH,
        "cache_path": CACHE_PATH,
        "embedding_path": EMBEDDING_MATRIX_PATH,
        "metadata_path": METADATA_PATH,
        "evaluation_results": evaluation_results,
        "feature_policy": FEATURE_POLICY,
        "api_called": api_called,
        "embedding_source": "api" if api_called else "saved",
    }


def prepare_full_dataset_embeddings(
    dataset_path: Path | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    show_progress: bool = True,
) -> dict[str, object]:
    resolved_dataset_path = dataset_path or DEDUPED_OUTPUT_PATH
    dataset = load_modeling_dataset(resolved_dataset_path).reset_index(drop=True)
    features, api_called = get_or_create_embeddings(
        dataset,
        cache_path=CACHE_PATH,
        embedding_path=EMBEDDING_MATRIX_PATH,
        dataset_path=resolved_dataset_path,
        batch_size=batch_size,
        show_progress=show_progress,
    )
    return {
        "dataset_rows": len(dataset),
        "embedding_dimensions": int(features.shape[1]),
        "embedding_path": EMBEDDING_MATRIX_PATH,
        "cache_path": CACHE_PATH,
        "api_called": api_called,
    }


def main() -> None:
    results = run_embedding_model(show_progress=True)
    print(f"Loaded {results['dataset_rows']:,} rows for the embedding model")
    print(f"Saved embedding model to: {results['model_path'].name}")
    print(f"Saved embedding cache to: {results['cache_path'].name}")
    print(f"Saved embedding matrix to: {results['embedding_path'].name}")
    print(f"Saved embedding metadata to: {results['metadata_path'].name}")
    print(f"OpenAI embedding API called: {results['api_called']}")
    print(f"Saved evaluation metrics to: {results['evaluation_results']['metrics_path'].name}")


if __name__ == "__main__":
    main()