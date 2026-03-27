"""Project entrypoint for the major pipeline steps."""

from __future__ import annotations

import argparse

from data import DEDUPED_OUTPUT_PATH
from data import UNIFIED_OUTPUT_PATH
from data import analyze_leakage
from data import deduplicate
from data import load_and_unify
from data import split_data
from eval import SplitEvaluation
from eval import format_evaluation
from eval import format_evaluation_comparison
from plot import format_observations
from plot import run_eda

AVAILABLE_APPROACHES = [
    "baseline",
    "embedding-logistic",
    "embedding-nb",
    "embedding-rf",
    "embedding-catboost",
    "agentic-single",
    "agentic-multi",
]
DEFAULT_APPROACHES = ["baseline", "embedding-logistic"]


def print_saved_visualizations(chart_paths: list[object]) -> None:
    print("=== Saved Visualizations ===")
    for chart_path in chart_paths:
        print(chart_path.name)


def run_baseline_approach() -> dict[str, object]:
    from baseline import build_baseline_pipeline
    from baseline import run_baseline_training
    from eval import run_evaluation_pipeline

    training_results = run_baseline_training()
    print(f"Loaded {training_results['dataset_rows']:,} rows from modeling dataset")
    print(f"Saved model artifact to: {training_results['model_path'].name}")
    print(f"Saved top features to: {training_results['features_path'].name}")
    print()

    evaluation_results = run_evaluation_pipeline(
        model_builder=build_baseline_pipeline,
        model_name="baseline",
        dataset_path=training_results["dataset_path"],
        feature_policy=training_results["feature_policy"],
    )
    print(f"Loaded {evaluation_results['dataset_rows']:,} rows for evaluation")
    print()
    print(format_evaluation(evaluation_results["random_evaluation"]))
    print()
    print(format_evaluation(evaluation_results["chronological_evaluation"]))
    print()
    print(f"Saved evaluation metrics to: {evaluation_results['metrics_path'].name}")

    return {
        "random_evaluation": evaluation_results["random_evaluation"],
        "chronological_evaluation": evaluation_results["chronological_evaluation"],
    }


def _run_embedding_variant(classifier_name: str) -> dict[str, object]:
    from embedding_model import run_embedding_model

    print(f"Starting embedding + {classifier_name} step...")
    print("If saved embeddings are missing or stale, OpenAI embedding generation will begin and show a progress bar.")
    results = run_embedding_model(classifier_name=classifier_name, show_progress=True)
    print()
    print(f"Loaded {results['dataset_rows']:,} rows for the embedding model")
    if results["embedding_source"] == "saved":
        print("Embedding source: reused saved embedding matrix")
    else:
        print("Embedding source: generated embeddings via OpenAI API")
    print(f"OpenAI embedding API called: {results['api_called']}")
    print(f"Saved evaluation metrics to: {results['evaluation_results']['metrics_path'].name}")
    print()
    print(format_evaluation(results["evaluation_results"]["random_evaluation"]))
    print()
    print(format_evaluation(results["evaluation_results"]["chronological_evaluation"]))

    return {
        "random_evaluation": results["evaluation_results"]["random_evaluation"],
        "chronological_evaluation": results["evaluation_results"]["chronological_evaluation"],
    }


def run_embedding_logistic_approach() -> dict[str, object]:
    return _run_embedding_variant("logistic")


def run_embedding_nb_approach() -> dict[str, object]:
    return _run_embedding_variant("naive-bayes")


def run_embedding_rf_approach() -> dict[str, object]:
    return _run_embedding_variant("random-forest")


def run_embedding_catboost_approach() -> dict[str, object]:
    return _run_embedding_variant("catboost")


def run_agentic_single_approach() -> dict[str, object]:
    from agentic_model import run_agentic_model

    print("Starting agentic-single chat model step...")
    agentic_results = run_agentic_model(model_label="agentic_single", show_progress=True)
    print()
    print(f"Queried {agentic_results['dataset_rows']:,} test rows for the agentic chat model")
    print(f"Deployment: {agentic_results['deployment']}")
    print(f"OpenAI chat API called: {agentic_results['api_called']}")
    print(f"Saved evaluation metrics to: {agentic_results['evaluation_results']['metrics_path'].name}")
    print()
    print(format_evaluation(agentic_results["evaluation_results"]["random_evaluation"]))
    print()
    print(format_evaluation(agentic_results["evaluation_results"]["chronological_evaluation"]))

    return {
        "random_evaluation": agentic_results["evaluation_results"]["random_evaluation"],
        "chronological_evaluation": agentic_results["evaluation_results"]["chronological_evaluation"],
    }


def run_agentic_multi_approach() -> dict[str, object]:
    from agentic_model import run_agentic_multi_model

    print("Starting agentic-multi (3-agent) step...")
    results = run_agentic_multi_model(model_label="agentic_multi", show_progress=True)
    print()
    print(f"Queried {results['dataset_rows']:,} test rows for the agentic-multi model")
    print(f"Deployment: {results['deployment']}")
    print(f"OpenAI API called: {results['api_called']}")
    print(f"Saved evaluation metrics to: {results['evaluation_results']['metrics_path'].name}")
    print()
    print(format_evaluation(results["evaluation_results"]["random_evaluation"]))
    print()
    print(format_evaluation(results["evaluation_results"]["chronological_evaluation"]))

    return {
        "random_evaluation": results["evaluation_results"]["random_evaluation"],
        "chronological_evaluation": results["evaluation_results"]["chronological_evaluation"],
    }


APPROACH_RUNNERS = {
    "baseline": run_baseline_approach,
    "embedding-logistic": run_embedding_logistic_approach,
    "embedding-nb": run_embedding_nb_approach,
    "embedding-rf": run_embedding_rf_approach,
    "embedding-catboost": run_embedding_catboost_approach,
    "agentic-single": run_agentic_single_approach,
    "agentic-multi": run_agentic_multi_approach,
}


def print_comparisons(results: dict[str, dict[str, object]]) -> None:
    names = list(results.keys())
    if len(names) < 2:
        return

    baseline_name = names[0]
    baseline_result = results[baseline_name]

    for candidate_name in names[1:]:
        candidate_result = results[candidate_name]
        for split_key, split_label in [("random_evaluation", "Random"), ("chronological_evaluation", "Chronological")]:
            baseline_eval = baseline_result.get(split_key)
            candidate_eval = candidate_result.get(split_key)
            if isinstance(baseline_eval, SplitEvaluation) and isinstance(candidate_eval, SplitEvaluation):
                print()
                print(
                    format_evaluation_comparison(
                        baseline_name=baseline_name,
                        baseline_evaluation=baseline_eval,
                        candidate_name=candidate_name,
                        candidate_evaluation=candidate_eval,
                    )
                )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fake news detection pipeline")
    parser.add_argument(
        "--approaches",
        nargs="+",
        choices=AVAILABLE_APPROACHES,
        default=DEFAULT_APPROACHES,
        help=f"Approaches to run and compare (default: {' '.join(DEFAULT_APPROACHES)})",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    approaches: list[str] = args.approaches

    # Step 1: load and unify the raw CSVs.
    unified = load_and_unify()
    print(f"Unified dataset: {len(unified):,} rows  (fake={int((unified['target']==1).sum()):,}, real={int((unified['target']==0).sum()):,})")
    unified.to_csv(UNIFIED_OUTPUT_PATH, index=False)
    print(f"Saved unified dataset to {UNIFIED_OUTPUT_PATH.name}")
    print()

    # Step 1b: leakage analysis.
    leakage = analyze_leakage(unified)
    print("=== Leakage Analysis ===")
    if "subject_by_target" in leakage:
        print("\nSubject → fake-rate (subjects perfectly predicting the label):")
        print(leakage["pure_leak_subjects"].to_string())
    if "year_by_target" in leakage:
        print("\nYear distribution by target:")
        print(leakage["year_by_target"].to_string())
    if "leaky_terms" in leakage and not leakage["leaky_terms"].empty:
        print(f"\nTop terms appearing almost exclusively in one class ({len(leakage['leaky_terms'])} terms):")
        print(leakage["leaky_terms"].head(15).to_string(index=False))
    print()

    # Step 1c: deduplicate.
    deduped = deduplicate(unified)
    print(f"After deduplication: {len(deduped):,} rows  (removed {len(unified) - len(deduped):,} duplicates)")
    deduped.to_csv(DEDUPED_OUTPUT_PATH, index=False)
    print(f"Saved deduplicated dataset to {DEDUPED_OUTPUT_PATH.name}")
    print()

    # Step 1d: show split sizes.
    splits = split_data(deduped)
    print(f"Data split — train: {len(splits['train']):,}, val: {len(splits['val']):,}, test: {len(splits['test']):,}")
    print()

    # Step 2: run EDA and save the plots.
    eda_results = run_eda()
    print(eda_results["summary"])
    print()
    print(format_observations(eda_results["observations"]))
    print()
    print_saved_visualizations(eda_results["charts"])
    print()

    # Step 3: run selected approaches.
    results: dict[str, dict[str, object]] = {}
    for approach in approaches:
        print()
        print(f"{'=' * 60}")
        print(f"Running approach: {approach}")
        print(f"{'=' * 60}")
        print()
        results[approach] = APPROACH_RUNNERS[approach]()

    # Step 4: print pairwise comparisons.
    if len(results) >= 2:
        print()
        print(f"{'=' * 60}")
        print("Pairwise Comparisons")
        print(f"{'=' * 60}")
        print_comparisons(results)
        print()


if __name__ == "__main__":
    main()