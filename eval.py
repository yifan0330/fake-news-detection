"""Evaluation utilities for binary fake-news classification."""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import asdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.metrics import average_precision_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import f1_score
from sklearn.metrics import precision_recall_fscore_support
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from data import DEDUPED_OUTPUT_PATH
from data import load_modeling_dataset


POSITIVE_LABEL = 1
RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent
EVAL_ARTIFACT_DIR = BASE_DIR / "evaluation_artifacts"


@dataclass
class SplitEvaluation:
    name: str
    train_size: int
    validation_size: int
    test_size: int
    threshold: float
    accuracy: float
    per_class_metrics: dict[str, dict[str, float | int]]
    overall_metrics: dict[str, dict[str, float]]
    pr_auc_fake: float
    roc_auc: float
    confusion_matrix: list[list[int]]
    positive_rate_test: float


def split_stratified(
    dataset: pd.DataFrame,
    target_column: str = "target",
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_frame, temp_frame = train_test_split(
        dataset,
        test_size=0.30,
        stratify=dataset[target_column],
        random_state=random_state,
    )
    validation_frame, test_frame = train_test_split(
        temp_frame,
        test_size=0.50,
        stratify=temp_frame[target_column],
        random_state=random_state,
    )
    return train_frame.copy(), validation_frame.copy(), test_frame.copy()


def split_chronological(
    dataset: pd.DataFrame,
    time_column: str = "date_parsed",
    tie_breaker_column: str = "row_id",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    sorted_frame = dataset.sort_values([time_column, tie_breaker_column])
    train_end = int(len(sorted_frame) * 0.70)
    validation_end = int(len(sorted_frame) * 0.85)
    train_frame = sorted_frame.iloc[:train_end].copy()
    validation_frame = sorted_frame.iloc[train_end:validation_end].copy()
    test_frame = sorted_frame.iloc[validation_end:].copy()
    return train_frame, validation_frame, test_frame


def find_best_threshold(
    y_true: pd.Series,
    probabilities: np.ndarray,
    positive_label: int = POSITIVE_LABEL,
) -> float:
    thresholds = np.linspace(0.10, 0.90, 81)
    best_threshold = 0.50
    best_score = -1.0

    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)
        score = f1_score(y_true, predictions, pos_label=positive_label, zero_division=0)
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def safe_average_precision(y_true, probabilities) -> float:
    unique_classes = np.unique(y_true)
    if len(unique_classes) < 2:
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(average_precision_score(y_true, probabilities))


def safe_roc_auc(y_true, probabilities) -> float:
    unique_classes = np.unique(y_true)
    if len(unique_classes) < 2:
        return float("nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(roc_auc_score(y_true, probabilities))


def format_metric(value: float) -> str:
    if isinstance(value, float) and math.isnan(value):
        return "n/a"
    return f"{value:.4f}"


def get_positive_scores(model, features: pd.Series | np.ndarray, positive_label: int = POSITIVE_LABEL) -> np.ndarray:
    if not hasattr(model, "predict_proba"):
        raise TypeError("The evaluator requires models that implement predict_proba().")
    probabilities = model.predict_proba(features)
    return probabilities[:, positive_label]


def build_split_evaluation(
    name: str,
    train_size: int,
    validation_size: int,
    test_targets,
    test_predictions,
    test_probabilities=None,
    threshold: float = 0.50,
) -> SplitEvaluation:
    test_targets = np.asarray(test_targets)
    test_predictions = np.asarray(test_predictions, dtype=int)
    if test_probabilities is None:
        test_probabilities = test_predictions.astype(float)
    else:
        test_probabilities = np.asarray(test_probabilities, dtype=float)

    labels = [0, 1]
    precisions, recalls, f1_scores, supports = precision_recall_fscore_support(
        test_targets,
        test_predictions,
        labels=labels,
        zero_division=0,
    )
    per_class_metrics = {
        "true": {
            "precision": float(precisions[0]),
            "recall": float(recalls[0]),
            "f1": float(f1_scores[0]),
            "support": int(supports[0]),
        },
        "fake": {
            "precision": float(precisions[1]),
            "recall": float(recalls[1]),
            "f1": float(f1_scores[1]),
            "support": int(supports[1]),
        },
    }
    overall_metrics = {
        "micro": {
            "precision": float(precision_score(test_targets, test_predictions, average="micro", zero_division=0)),
            "recall": float(recall_score(test_targets, test_predictions, average="micro", zero_division=0)),
            "f1": float(f1_score(test_targets, test_predictions, average="micro", zero_division=0)),
        },
        "macro": {
            "precision": float(precision_score(test_targets, test_predictions, average="macro", zero_division=0)),
            "recall": float(recall_score(test_targets, test_predictions, average="macro", zero_division=0)),
            "f1": float(f1_score(test_targets, test_predictions, average="macro", zero_division=0)),
        },
        "weighted": {
            "precision": float(precision_score(test_targets, test_predictions, average="weighted", zero_division=0)),
            "recall": float(recall_score(test_targets, test_predictions, average="weighted", zero_division=0)),
            "f1": float(f1_score(test_targets, test_predictions, average="weighted", zero_division=0)),
        },
    }

    return SplitEvaluation(
        name=name,
        train_size=train_size,
        validation_size=validation_size,
        test_size=len(test_targets),
        threshold=threshold,
        accuracy=accuracy_score(test_targets, test_predictions),
        per_class_metrics=per_class_metrics,
        overall_metrics=overall_metrics,
        pr_auc_fake=safe_average_precision(test_targets, test_probabilities),
        roc_auc=safe_roc_auc(test_targets, test_probabilities),
        confusion_matrix=confusion_matrix(test_targets, test_predictions).tolist(),
        positive_rate_test=float(np.mean(test_targets)),
    )


def evaluate_binary_estimator(
    model,
    name: str,
    train_features,
    train_targets,
    validation_features,
    validation_targets,
    test_features,
    test_targets,
    positive_label: int = POSITIVE_LABEL,
) -> SplitEvaluation:
    model.fit(train_features, train_targets)

    validation_probabilities = get_positive_scores(model, validation_features, positive_label)
    threshold = find_best_threshold(validation_targets, validation_probabilities, positive_label)

    test_probabilities = get_positive_scores(model, test_features, positive_label)
    test_predictions = (test_probabilities >= threshold).astype(int)
    return build_split_evaluation(
        name=name,
        train_size=len(train_targets),
        validation_size=len(validation_targets),
        test_targets=test_targets,
        test_predictions=test_predictions,
        test_probabilities=test_probabilities,
        threshold=threshold,
    )


def evaluate_binary_predictions(
    name: str,
    train_size: int,
    validation_size: int,
    test_targets,
    test_predictions,
    test_probabilities=None,
) -> SplitEvaluation:
    return build_split_evaluation(
        name=name,
        train_size=train_size,
        validation_size=validation_size,
        test_targets=test_targets,
        test_predictions=test_predictions,
        test_probabilities=test_probabilities,
        threshold=0.50,
    )


def evaluate_binary_classifier(
    model: Pipeline,
    name: str,
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    text_column: str = "combined_text",
    target_column: str = "target",
    positive_label: int = POSITIVE_LABEL,
) -> SplitEvaluation:
    return evaluate_binary_estimator(
        name=name,
        model=model,
        train_features=train_frame[text_column],
        train_targets=train_frame[target_column],
        validation_features=validation_frame[text_column],
        validation_targets=validation_frame[target_column],
        test_features=test_frame[text_column],
        test_targets=test_frame[target_column],
        positive_label=positive_label,
    )


def format_evaluation(evaluation: SplitEvaluation) -> str:
    fake_metrics = evaluation.per_class_metrics["fake"]
    lines = [
        f"=== {evaluation.name} ===",
        f"train={evaluation.train_size:,} validation={evaluation.validation_size:,} test={evaluation.test_size:,}",
        f"threshold={evaluation.threshold:.2f}",
        f"accuracy={evaluation.accuracy:.4f}",
        (
            "per_class_true="
            f"precision:{evaluation.per_class_metrics['true']['precision']:.4f} "
            f"recall:{evaluation.per_class_metrics['true']['recall']:.4f} "
            f"f1:{evaluation.per_class_metrics['true']['f1']:.4f} "
            f"support:{evaluation.per_class_metrics['true']['support']}"
        ),
        (
            "per_class_fake="
            f"precision:{evaluation.per_class_metrics['fake']['precision']:.4f} "
            f"recall:{evaluation.per_class_metrics['fake']['recall']:.4f} "
            f"f1:{evaluation.per_class_metrics['fake']['f1']:.4f} "
            f"support:{evaluation.per_class_metrics['fake']['support']}"
        ),
        (
            "overall_macro="
            f"precision:{evaluation.overall_metrics['macro']['precision']:.4f} "
            f"recall:{evaluation.overall_metrics['macro']['recall']:.4f} "
            f"f1:{evaluation.overall_metrics['macro']['f1']:.4f}"
        ),
        (
            "overall_weighted="
            f"precision:{evaluation.overall_metrics['weighted']['precision']:.4f} "
            f"recall:{evaluation.overall_metrics['weighted']['recall']:.4f} "
            f"f1:{evaluation.overall_metrics['weighted']['f1']:.4f}"
        ),
        (
            "overall_micro="
            f"precision:{evaluation.overall_metrics['micro']['precision']:.4f} "
            f"recall:{evaluation.overall_metrics['micro']['recall']:.4f} "
            f"f1:{evaluation.overall_metrics['micro']['f1']:.4f}"
        ),
        f"fake_class_summary=precision:{fake_metrics['precision']:.4f} recall:{fake_metrics['recall']:.4f} f1:{fake_metrics['f1']:.4f}",
        f"pr_auc_fake={format_metric(evaluation.pr_auc_fake)}",
        f"roc_auc={format_metric(evaluation.roc_auc)}",
        f"positive_rate_test={evaluation.positive_rate_test:.4f}",
        f"confusion_matrix={evaluation.confusion_matrix}",
    ]
    return "\n".join(lines)


def print_evaluation(evaluation: SplitEvaluation) -> None:
    print(format_evaluation(evaluation))
    print()


def build_metrics_payload(
    model_name: str,
    dataset_path: Path,
    rows_used: int,
    evaluations: list[SplitEvaluation],
    feature_policy: dict[str, list[str]] | None = None,
) -> dict[str, object]:
    recommended_threshold = evaluations[0].threshold if evaluations else 0.50
    return {
        "model_name": model_name,
        "dataset_path": dataset_path.name,
        "rows_used": rows_used,
        "feature_policy": feature_policy or {},
        "evaluations": [asdict(evaluation) for evaluation in evaluations],
        "recommended_threshold": recommended_threshold,
    }


def save_evaluation_metrics(metrics_payload: dict[str, object], output_path: Path) -> Path:
    output_path.parent.mkdir(exist_ok=True)
    output_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    return output_path


def run_text_evaluation_pipeline(
    model_builder: Callable[[], Pipeline],
    model_name: str,
    dataset: pd.DataFrame,
    dataset_path: Path,
    text_column: str = "combined_text",
    target_column: str = "target",
    feature_policy: dict[str, list[str]] | None = None,
    output_dir: Path = EVAL_ARTIFACT_DIR,
) -> dict[str, object]:
    random_train, random_validation, random_test = split_stratified(dataset, target_column=target_column)
    chronological_train, chronological_validation, chronological_test = split_chronological(dataset)

    random_evaluation = evaluate_binary_classifier(
        model=model_builder(),
        name="Stratified Random Split",
        train_frame=random_train,
        validation_frame=random_validation,
        test_frame=random_test,
        text_column=text_column,
        target_column=target_column,
    )
    chronological_evaluation = evaluate_binary_classifier(
        model=model_builder(),
        name="Chronological Split",
        train_frame=chronological_train,
        validation_frame=chronological_validation,
        test_frame=chronological_test,
        text_column=text_column,
        target_column=target_column,
    )

    metrics_payload = build_metrics_payload(
        model_name=model_name,
        dataset_path=dataset_path,
        rows_used=int(len(dataset)),
        evaluations=[random_evaluation, chronological_evaluation],
        feature_policy=feature_policy,
    )
    metrics_path = save_evaluation_metrics(metrics_payload, output_dir / f"{model_name}_metrics.json")

    return {
        "dataset_rows": len(dataset),
        "random_evaluation": random_evaluation,
        "chronological_evaluation": chronological_evaluation,
        "metrics_payload": metrics_payload,
        "metrics_path": metrics_path,
    }


def run_evaluation_pipeline(
    model_builder: Callable[[], Pipeline],
    model_name: str,
    dataset_path: Path | None = None,
    text_column: str = "combined_text",
    target_column: str = "target",
    feature_policy: dict[str, list[str]] | None = None,
    output_dir: Path = EVAL_ARTIFACT_DIR,
) -> dict[str, object]:
    resolved_dataset_path = dataset_path or DEDUPED_OUTPUT_PATH
    dataset = load_modeling_dataset(resolved_dataset_path)
    return run_text_evaluation_pipeline(
        model_builder=model_builder,
        model_name=model_name,
        dataset=dataset,
        dataset_path=resolved_dataset_path,
        text_column=text_column,
        target_column=target_column,
        feature_policy=feature_policy,
        output_dir=output_dir,
    )


def run_feature_evaluation_pipeline(
    model_builder: Callable[[], object],
    model_name: str,
    dataset: pd.DataFrame,
    features: np.ndarray,
    dataset_path: Path,
    target_column: str = "target",
    feature_policy: dict[str, list[str]] | None = None,
    output_dir: Path = EVAL_ARTIFACT_DIR,
) -> dict[str, object]:
    random_train, random_validation, random_test = split_stratified(dataset, target_column=target_column)
    chronological_train, chronological_validation, chronological_test = split_chronological(dataset)

    random_evaluation = evaluate_binary_estimator(
        model=model_builder(),
        name="Stratified Random Split",
        train_features=features[random_train.index.to_numpy()],
        train_targets=random_train[target_column].to_numpy(),
        validation_features=features[random_validation.index.to_numpy()],
        validation_targets=random_validation[target_column].to_numpy(),
        test_features=features[random_test.index.to_numpy()],
        test_targets=random_test[target_column].to_numpy(),
    )
    chronological_evaluation = evaluate_binary_estimator(
        model=model_builder(),
        name="Chronological Split",
        train_features=features[chronological_train.index.to_numpy()],
        train_targets=chronological_train[target_column].to_numpy(),
        validation_features=features[chronological_validation.index.to_numpy()],
        validation_targets=chronological_validation[target_column].to_numpy(),
        test_features=features[chronological_test.index.to_numpy()],
        test_targets=chronological_test[target_column].to_numpy(),
    )

    metrics_payload = build_metrics_payload(
        model_name=model_name,
        dataset_path=dataset_path,
        rows_used=int(len(dataset)),
        evaluations=[random_evaluation, chronological_evaluation],
        feature_policy=feature_policy,
    )
    metrics_path = save_evaluation_metrics(metrics_payload, output_dir / f"{model_name}_metrics.json")

    return {
        "dataset_rows": len(dataset),
        "random_evaluation": random_evaluation,
        "chronological_evaluation": chronological_evaluation,
        "metrics_payload": metrics_payload,
        "metrics_path": metrics_path,
    }


def run_prediction_evaluation_pipeline(
    model_name: str,
    dataset: pd.DataFrame,
    predictions: np.ndarray,
    dataset_path: Path,
    probabilities: np.ndarray | None = None,
    target_column: str = "target",
    feature_policy: dict[str, list[str]] | None = None,
    output_dir: Path = EVAL_ARTIFACT_DIR,
) -> dict[str, object]:
    predictions = np.asarray(predictions, dtype=int)
    probabilities_array = None if probabilities is None else np.asarray(probabilities, dtype=float)

    random_train, random_validation, random_test = split_stratified(dataset, target_column=target_column)
    chronological_train, chronological_validation, chronological_test = split_chronological(dataset)

    random_probabilities = None
    chronological_probabilities = None
    if probabilities_array is not None:
        random_probabilities = probabilities_array[random_test.index.to_numpy()]
        chronological_probabilities = probabilities_array[chronological_test.index.to_numpy()]

    random_evaluation = evaluate_binary_predictions(
        name="Stratified Random Split",
        train_size=len(random_train),
        validation_size=len(random_validation),
        test_targets=random_test[target_column].to_numpy(),
        test_predictions=predictions[random_test.index.to_numpy()],
        test_probabilities=random_probabilities,
    )
    chronological_evaluation = evaluate_binary_predictions(
        name="Chronological Split",
        train_size=len(chronological_train),
        validation_size=len(chronological_validation),
        test_targets=chronological_test[target_column].to_numpy(),
        test_predictions=predictions[chronological_test.index.to_numpy()],
        test_probabilities=chronological_probabilities,
    )

    metrics_payload = build_metrics_payload(
        model_name=model_name,
        dataset_path=dataset_path,
        rows_used=int(len(dataset)),
        evaluations=[random_evaluation, chronological_evaluation],
        feature_policy=feature_policy,
    )
    metrics_path = save_evaluation_metrics(metrics_payload, output_dir / f"{model_name}_metrics.json")

    return {
        "dataset_rows": len(dataset),
        "random_evaluation": random_evaluation,
        "chronological_evaluation": chronological_evaluation,
        "metrics_payload": metrics_payload,
        "metrics_path": metrics_path,
    }


def format_evaluation_comparison(
    baseline_name: str,
    baseline_evaluation: SplitEvaluation,
    candidate_name: str,
    candidate_evaluation: SplitEvaluation,
) -> str:
    baseline_fake = baseline_evaluation.per_class_metrics["fake"]
    candidate_fake = candidate_evaluation.per_class_metrics["fake"]
    lines = [
        f"=== Comparison: {candidate_name} vs {baseline_name} ({baseline_evaluation.name}) ===",
        (
            f"accuracy: {baseline_name}={baseline_evaluation.accuracy:.4f} | "
            f"{candidate_name}={candidate_evaluation.accuracy:.4f}"
        ),
        (
            f"fake_precision: {baseline_name}={baseline_fake['precision']:.4f} | "
            f"{candidate_name}={candidate_fake['precision']:.4f}"
        ),
        (
            f"fake_recall: {baseline_name}={baseline_fake['recall']:.4f} | "
            f"{candidate_name}={candidate_fake['recall']:.4f}"
        ),
        (
            f"fake_f1: {baseline_name}={baseline_fake['f1']:.4f} | "
            f"{candidate_name}={candidate_fake['f1']:.4f}"
        ),
        (
            f"macro_f1: {baseline_name}={baseline_evaluation.overall_metrics['macro']['f1']:.4f} | "
            f"{candidate_name}={candidate_evaluation.overall_metrics['macro']['f1']:.4f}"
        ),
        (
            f"roc_auc: {baseline_name}={format_metric(baseline_evaluation.roc_auc)} | "
            f"{candidate_name}={format_metric(candidate_evaluation.roc_auc)}"
        ),
        (
            f"pr_auc_fake: {baseline_name}={format_metric(baseline_evaluation.pr_auc_fake)} | "
            f"{candidate_name}={format_metric(candidate_evaluation.pr_auc_fake)}"
        ),
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print("Evaluation helpers module loaded.")