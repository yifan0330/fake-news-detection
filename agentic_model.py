"""Agentic fake-news classifiers using OpenAI chat labels."""

from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from tqdm import tqdm

from client import AZURE_OPENAI_CHAT_DEPLOYMENT
from client import get_chat_completion
from data import DEDUPED_OUTPUT_PATH
from data import load_modeling_dataset
from eval import RANDOM_STATE
from eval import build_split_evaluation
from eval import format_evaluation
from eval import save_evaluation_metrics
from eval import build_metrics_payload
from eval import split_chronological
from eval import split_stratified


BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "agentic_artifacts"
CACHE_PATH = ARTIFACT_DIR / "agentic_chat_cache.joblib"
PREDICTIONS_PATH = ARTIFACT_DIR / "agentic_chat_predictions.csv"
METADATA_PATH = ARTIFACT_DIR / "agentic_chat_metadata.json"
DEFAULT_CHAT_DEPLOYMENT = AZURE_OPENAI_CHAT_DEPLOYMENT
DEFAULT_MAX_ROWS = 64
DEFAULT_MAX_COMPLETION_TOKENS = 1024

FEATURE_POLICY = {
    "included": ["title", "text", f"openai_chat_label({DEFAULT_CHAT_DEPLOYMENT})"],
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

SYSTEM_PROMPT = (
    "You are a fake news detector. "
    "Given a news article, decide whether it is FAKE or REAL. "
    "In this task, 'fake news' refers to articles from unreliable, partisan, or "
    "sensationalist sources that use emotionally charged language, editorializing, "
    "exaggeration, or clickbait-style headlines — even if the underlying events are real. "
    "'Real news' refers to articles from professional news organizations (e.g. Reuters, AP) "
    "that use neutral, factual reporting with datelines, attributed quotes, and restrained tone.\n"
    "\n"
    "Here are some examples:\n"
    "\n"
    "Example 1:\n"
    "Title: Treason Accusations RAIN DOWN On Trump As He Cheers On Russia Against American Media\n"
    "Verdict: True (fake news — sensationalist headline, emotional language, editorial tone)\n"
    "\n"
    "Example 2:\n"
    "Title: Palestinian billionaire Masri detained in Saudi Arabia: sources\n"
    "Verdict: False (real news — Reuters dateline, neutral reporting, attributed sources)\n"
    "\n"
    "Example 3:\n"
    "Title: Over 500 NFL Players Plan To Tell Trump To F*** Off Today In The Best Way Possible\n"
    "Verdict: True (fake news — vulgar clickbait headline, partisan framing, no attribution)\n"
    "\n"
    "Example 4:\n"
    "Title: France's far-left leader urges French 'resistance' against Macron\n"
    "Verdict: False (real news — Reuters, balanced reporting, professional tone)\n"
    "\n"
    "Now classify the following article. "
    "Respond with exactly one word: True or False. "
    "True means fake news. False means real news."
)


def select_balanced_subset(
    dataset: pd.DataFrame,
    max_rows: int,
    random_state: int = RANDOM_STATE,
) -> pd.DataFrame:
    if max_rows >= len(dataset):
        return dataset.reset_index(drop=True)

    labels = sorted(dataset["target"].unique().tolist())
    base_rows_per_label = max_rows // len(labels)
    remainder = max_rows % len(labels)
    samples: list[pd.DataFrame] = []

    for label_index, label in enumerate(labels):
        label_rows = dataset.loc[dataset["target"] == label].copy()
        sample_size = min(len(label_rows), base_rows_per_label + (1 if label_index < remainder else 0))
        samples.append(label_rows.sample(n=sample_size, random_state=random_state))

    subset = pd.concat(samples, ignore_index=True)
    subset = subset.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    return subset


def build_article_prompt(title: str, text: str) -> str:
    clean_title = (title or "").strip()
    clean_text = (text or "").strip()
    return (
        f"Title: {clean_title}\n\n"
        f"Article:\n{clean_text}\n\n"
        "Is this article fake news? Answer with exactly one word: True or False."
    )


def parse_agent_label(response_text: str) -> int | None:
    """Parse LLM response into a binary label.

    Returns 1 for True (fake), 0 for False (real), or None if unparseable.
    """
    cleaned = response_text.strip().rstrip(".")
    match = re.search(r"\b(TRUE|FALSE)\b", cleaned.upper())
    if match is None:
        return None
    return 1 if match.group(1) == "TRUE" else 0


def build_cache_key(content_hash: str, deployment: str) -> str:
    return f"{deployment}:{content_hash}"


def load_agentic_cache(cache_path: Path = CACHE_PATH) -> dict[str, object]:
    if not cache_path.exists():
        return {"predictions": {}}
    return joblib.load(cache_path)


def save_agentic_cache(cache: dict[str, object], cache_path: Path = CACHE_PATH) -> None:
    cache_path.parent.mkdir(exist_ok=True)
    joblib.dump(cache, cache_path)


def classify_article(
    title: str,
    text: str,
    deployment: str = DEFAULT_CHAT_DEPLOYMENT,
    max_completion_tokens: int = DEFAULT_MAX_COMPLETION_TOKENS,
) -> tuple[int | None, str]:
    try:
        response_text = get_chat_completion(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_article_prompt(title, text)},
            ],
            model=deployment,
            max_completion_tokens=max_completion_tokens,
        )
    except Exception as exc:
        print(f"Warning: LLM call failed ({type(exc).__name__}): {exc}")
        return None, f"[ERROR] {exc}"
    return parse_agent_label(response_text), response_text.strip()


def get_or_create_agentic_predictions(
    dataset: pd.DataFrame,
    cache_path: Path = CACHE_PATH,
    deployment: str = DEFAULT_CHAT_DEPLOYMENT,
    max_completion_tokens: int = DEFAULT_MAX_COMPLETION_TOKENS,
    show_progress: bool = False,
) -> tuple[np.ndarray, list[str], bool]:
    cache = load_agentic_cache(cache_path)
    prediction_lookup: dict[str, dict[str, object]] = cache.get("predictions", {})

    missing_rows: list[tuple[int, pd.Series]] = []
    for index, row in dataset.iterrows():
        cache_key = build_cache_key(str(row["content_hash"]), deployment)
        if cache_key not in prediction_lookup:
            missing_rows.append((index, row))

    api_called = False
    iterator = missing_rows
    if show_progress and missing_rows:
        iterator = tqdm(missing_rows, desc="Classifying news with OpenAI chat", unit="article")

    for index, row in iterator:
        predicted_label, raw_response = classify_article(
            title=str(row["title"]),
            text=str(row["text"]),
            deployment=deployment,
            max_completion_tokens=max_completion_tokens,
        )
        label_value = predicted_label  # int or None
        prediction_lookup[build_cache_key(str(row["content_hash"]), deployment)] = {
            "label": label_value,
            "response": raw_response,
        }
        api_called = True
        save_agentic_cache({"predictions": prediction_lookup}, cache_path)

    # Build output arrays, treating None labels as 0 for evaluation
    # but tracking them so the caller can report unparseable count.
    predictions = np.zeros(len(dataset), dtype=int)
    raw_responses = [""] * len(dataset)
    none_count = 0
    for index, row in dataset.iterrows():
        entry = prediction_lookup[build_cache_key(str(row["content_hash"]), deployment)]
        label = entry["label"]
        if label is None:
            none_count += 1
            predictions[index] = 0  # default to "real" when unparseable
        else:
            predictions[index] = int(label)
        raw_responses[index] = str(entry.get("response", ""))

    if none_count > 0:
        print(f"Warning: {none_count} responses could not be parsed as True/False (treated as False/real)")

    return predictions, raw_responses, api_called


def save_agentic_artifacts(
    dataset: pd.DataFrame,
    predictions: np.ndarray,
    raw_responses: list[str],
    dataset_path: Path,
    deployment: str,
    max_rows: int | None,
    model_label: str = "agentic_single",
) -> Path:
    ARTIFACT_DIR.mkdir(exist_ok=True)
    predictions_path = ARTIFACT_DIR / f"{model_label}_predictions.csv"
    prediction_frame = dataset.loc[:, ["row_id", "content_hash", "target", "target_label", "title"]].copy()
    prediction_frame["predicted_target"] = predictions
    prediction_frame["predicted_target_label"] = np.where(predictions == 1, "fake", "true")
    prediction_frame["llm_raw_response"] = raw_responses
    prediction_frame.to_csv(predictions_path, index=False)
    return predictions_path


def run_agentic_model(
    model_label: str = "agentic_single",
    dataset_path: Path | None = None,
    deployment: str = DEFAULT_CHAT_DEPLOYMENT,
    max_rows: int | None = DEFAULT_MAX_ROWS,
    max_completion_tokens: int = DEFAULT_MAX_COMPLETION_TOKENS,
    show_progress: bool = True,
) -> dict[str, object]:
    resolved_dataset_path = dataset_path or DEDUPED_OUTPUT_PATH
    full_dataset = load_modeling_dataset(resolved_dataset_path).reset_index(drop=True)

    # Split the full dataset the same way as other approaches
    random_train, random_val, random_test = split_stratified(full_dataset)
    chrono_train, chrono_val, chrono_test = split_chronological(full_dataset)

    # Sample balanced subsets from test splits only
    if max_rows is not None:
        random_test_subset = select_balanced_subset(random_test.reset_index(drop=True), max_rows=max_rows)
        chrono_test_subset = select_balanced_subset(chrono_test.reset_index(drop=True), max_rows=max_rows)
    else:
        random_test_subset = random_test.reset_index(drop=True)
        chrono_test_subset = chrono_test.reset_index(drop=True)

    # Query LLM for both test subsets (cache avoids duplicate calls)
    all_test_rows = pd.concat([random_test_subset, chrono_test_subset], ignore_index=True)
    all_test_rows = all_test_rows.drop_duplicates(subset="content_hash").reset_index(drop=True)
    _, _, api_called = get_or_create_agentic_predictions(
        all_test_rows,
        cache_path=CACHE_PATH,
        deployment=deployment,
        max_completion_tokens=max_completion_tokens,
        show_progress=show_progress,
    )

    # Get predictions for each test subset
    random_predictions, random_responses, _ = get_or_create_agentic_predictions(
        random_test_subset, cache_path=CACHE_PATH, deployment=deployment,
        max_completion_tokens=max_completion_tokens, show_progress=False,
    )
    chrono_predictions, chrono_responses, _ = get_or_create_agentic_predictions(
        chrono_test_subset, cache_path=CACHE_PATH, deployment=deployment,
        max_completion_tokens=max_completion_tokens, show_progress=False,
    )

    # Build evaluations directly (no train/val needed for agentic)
    random_evaluation = build_split_evaluation(
        name="Stratified Random Split",
        train_size=len(random_train),
        validation_size=len(random_val),
        test_targets=random_test_subset["target"].to_numpy(),
        test_predictions=random_predictions,
        test_probabilities=random_predictions.astype(float),
    )
    chrono_evaluation = build_split_evaluation(
        name="Chronological Split",
        train_size=len(chrono_train),
        validation_size=len(chrono_val),
        test_targets=chrono_test_subset["target"].to_numpy(),
        test_predictions=chrono_predictions,
        test_probabilities=chrono_predictions.astype(float),
    )

    # Save artifacts
    predictions_path = save_agentic_artifacts(
        all_test_rows, *get_or_create_agentic_predictions(
            all_test_rows, cache_path=CACHE_PATH, deployment=deployment,
            max_completion_tokens=max_completion_tokens, show_progress=False,
        )[:2], resolved_dataset_path, deployment, max_rows, model_label=model_label,
    )

    METADATA_PATH.parent.mkdir(exist_ok=True)
    METADATA_PATH.write_text(
        json.dumps(
            {
                "model_label": model_label,
                "dataset_path": resolved_dataset_path.name,
                "full_dataset_rows": int(len(full_dataset)),
                "random_test_rows": int(len(random_test_subset)),
                "chrono_test_rows": int(len(chrono_test_subset)),
                "unique_queried_rows": int(len(all_test_rows)),
                "deployment": deployment,
                "default_max_rows": DEFAULT_MAX_ROWS,
                "run_max_rows": max_rows,
                "cache_path": CACHE_PATH.name,
                "predictions_path": predictions_path.name,
                "feature_policy": FEATURE_POLICY,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    metrics_payload = build_metrics_payload(
        model_name=model_label,
        dataset_path=resolved_dataset_path,
        rows_used=int(len(all_test_rows)),
        evaluations=[random_evaluation, chrono_evaluation],
        feature_policy=FEATURE_POLICY,
    )
    metrics_path = save_evaluation_metrics(metrics_payload, ARTIFACT_DIR / f"{model_label}_metrics.json")

    return {
        "dataset_rows": len(all_test_rows),
        "dataset": all_test_rows,
        "predictions_path": predictions_path,
        "metadata_path": METADATA_PATH,
        "evaluation_results": {
            "random_evaluation": random_evaluation,
            "chronological_evaluation": chrono_evaluation,
            "metrics_payload": metrics_payload,
            "metrics_path": metrics_path,
        },
        "feature_policy": FEATURE_POLICY,
        "api_called": api_called,
        "deployment": deployment,
        "max_rows": max_rows,
    }


def main() -> None:
    results = run_agentic_model(show_progress=True)
    print(f"Queried {results['dataset_rows']:,} test rows for the agentic chat model")
    print(f"Deployment: {results['deployment']}")
    print(f"Saved predictions to: {results['predictions_path'].name}")
    print(f"Saved metadata to: {results['metadata_path'].name}")
    print(f"OpenAI chat API called: {results['api_called']}")
    print(f"Saved evaluation metrics to: {results['evaluation_results']['metrics_path'].name}")
    print()
    print(format_evaluation(results["evaluation_results"]["random_evaluation"]))
    print()
    print(format_evaluation(results["evaluation_results"]["chronological_evaluation"]))


# ---------------------------------------------------------------------------
# Multi-agent pipeline: agentic-multi
# ---------------------------------------------------------------------------

MULTI_CACHE_PATH = ARTIFACT_DIR / "agentic_multi_cache.joblib"
DEFAULT_MULTI_MAX_ROWS = 64

MULTI_FEATURE_POLICY = {
    "included": [
        "title",
        "text",
        "agent1_research",
        "agent2_analysis",
        f"agent3_verdict({DEFAULT_CHAT_DEPLOYMENT})",
    ],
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

AGENT1_SYSTEM_PROMPT = (
    "You are a news research assistant. Given a news article, your task is to assess "
    "its journalistic quality and source reliability — NOT just whether the events described are real.\n"
    "\n"
    "In this task, 'fake news' means articles from unreliable, partisan, or sensationalist "
    "sources that use emotionally charged language, editorializing, exaggeration, or clickbait "
    "headlines. 'Real news' means articles from professional wire services (Reuters, AP) or "
    "established outlets using neutral, attributed reporting.\n"
    "\n"
    "Research the following:\n"
    "1. Can you identify the likely source outlet? Is it a known partisan/unreliable site?\n"
    "2. Is the writing style sensationalist, editorial, or neutral/professional?\n"
    "3. Does the article use attributed quotes, datelines, and balanced framing?\n"
    "4. Find related coverage from major outlets if possible.\n"
    "\n"
    "Example — FAKE source style: 'Trump Wakes Up To Scream At Black People' (emotional, editorializing)\n"
    "Example — REAL source style: 'Malaysia's Mahathir calls Trump a villain for Jerusalem plan' "
    "(Reuters dateline, neutral tone, attributed quotes)"
)

AGENT2_SYSTEM_PROMPT = (
    "You are a news verification analyst. You are given an original news article "
    "and related information gathered by a research assistant. Analyze whether the "
    "original article is likely FAKE or REAL.\n"
    "\n"
    "IMPORTANT: In this task, 'fake news' does NOT require fabricated facts. Articles are "
    "labeled 'fake' if they come from unreliable, partisan, or sensationalist sources, even "
    "if the underlying events are real. Key indicators of FAKE:\n"
    "- Sensationalist or clickbait headlines (ALL CAPS, profanity, emotional language)\n"
    "- Editorial/opinion tone presented as news\n"
    "- Partisan framing with no attempt at balance\n"
    "- Missing datelines, no wire service attribution\n"
    "- Informal, blog-style writing\n"
    "\n"
    "Key indicators of REAL:\n"
    "- Reuters/AP dateline format\n"
    "- Neutral, professional tone\n"
    "- Attributed quotes and named sources\n"
    "- Balanced coverage of multiple perspectives\n"
    "\n"
    "Write a brief analysis (3-5 sentences) focusing on source reliability, writing style, "
    "headline tone, and journalistic standards — not just whether the facts are true."
)

AGENT3_SYSTEM_PROMPT = (
    "You are a final decision maker. Given an analysis of a news article, "
    "decide whether the article is fake news.\n"
    "\n"
    "Remember: 'fake news' here means the article comes from an unreliable, partisan, or "
    "sensationalist source — even if the events described actually happened. If the analysis "
    "indicates sensationalist tone, clickbait headlines, editorial language, or partisan "
    "framing, classify it as FAKE (True). If it shows neutral, professional, wire-service "
    "style reporting, classify it as REAL (False).\n"
    "\n"
    "Respond with exactly one word: True or False. "
    "True means fake news. False means real news."
)


def build_agent1_prompt(title: str, text: str) -> str:
    clean_title = (title or "").strip()
    clean_text = (text or "").strip()[:3000]
    return (
        f"Title: {clean_title}\n\n"
        f"Article excerpt:\n{clean_text}\n\n"
        "Based on your knowledge, find related news coverage and sources for this story. "
        "List the most relevant items with source names and what they reported."
    )


def build_agent2_prompt(title: str, text: str, research: str) -> str:
    clean_title = (title or "").strip()
    clean_text = (text or "").strip()[:3000]
    return (
        f"=== ORIGINAL ARTICLE ===\n"
        f"Title: {clean_title}\n\n"
        f"Article:\n{clean_text}\n\n"
        f"=== RESEARCH FINDINGS ===\n"
        f"{research}\n\n"
        "Analyze whether the original article is likely fake or real based on "
        "the research findings above."
    )


def build_agent3_prompt(analysis: str) -> str:
    return (
        f"Analysis:\n{analysis}\n\n"
        "Based on this analysis, is the original article fake news? "
        "Answer with exactly one word: True or False."
    )


def build_multi_cache_key(content_hash: str, deployment: str) -> str:
    return f"multi:{deployment}:{content_hash}"


def load_multi_cache(cache_path: Path = MULTI_CACHE_PATH) -> dict[str, object]:
    if not cache_path.exists():
        return {"predictions": {}}
    return joblib.load(cache_path)


def save_multi_cache(cache: dict[str, object], cache_path: Path = MULTI_CACHE_PATH) -> None:
    cache_path.parent.mkdir(exist_ok=True)
    joblib.dump(cache, cache_path)


def run_agent1_research(
    title: str,
    text: str,
    deployment: str,
) -> str:
    """Agent 1: research related news items and sources using LLM knowledge."""
    try:
        return get_chat_completion(
            messages=[
                {"role": "system", "content": AGENT1_SYSTEM_PROMPT},
                {"role": "user", "content": build_agent1_prompt(title, text)},
            ],
            model=deployment,
            max_completion_tokens=2048,
        ).strip()
    except Exception as exc:
        print(f"Warning: Agent 1 (research) failed ({type(exc).__name__}): {exc}")
        raise


def run_agent2_analysis(
    title: str,
    text: str,
    research: str,
    deployment: str,
) -> str:
    """Agent 2: analyze the article against research findings."""
    try:
        return get_chat_completion(
            messages=[
                {"role": "system", "content": AGENT2_SYSTEM_PROMPT},
                {"role": "user", "content": build_agent2_prompt(title, text, research)},
            ],
            model=deployment,
            max_completion_tokens=2048,
        ).strip()
    except Exception as exc:
        print(f"Warning: Agent 2 (analysis) failed ({type(exc).__name__}): {exc}")
        raise


def run_agent3_verdict(analysis: str, deployment: str) -> tuple[int | None, str]:
    """Agent 3: make final True/False decision from the analysis."""
    try:
        response = get_chat_completion(
            messages=[
                {"role": "system", "content": AGENT3_SYSTEM_PROMPT},
                {"role": "user", "content": build_agent3_prompt(analysis)},
            ],
            model=deployment,
            max_completion_tokens=1024,
        ).strip()
    except Exception as exc:
        print(f"Warning: Agent 3 (verdict) failed ({type(exc).__name__}): {exc}")
        raise
    return parse_agent_label(response), response


def classify_article_multi(
    title: str,
    text: str,
    deployment: str = DEFAULT_CHAT_DEPLOYMENT,
) -> dict[str, object]:
    """Run the full 3-agent pipeline for one article."""
    try:
        research = run_agent1_research(title, text, deployment)
        analysis = run_agent2_analysis(title, text, research, deployment)
        label, verdict_response = run_agent3_verdict(analysis, deployment)
    except Exception:
        return {
            "research": "",
            "analysis": "",
            "verdict_response": "[ERROR] pipeline failed",
            "label": None,
        }
    return {
        "research": research,
        "analysis": analysis,
        "verdict_response": verdict_response,
        "label": label,
    }


def get_or_create_multi_predictions(
    dataset: pd.DataFrame,
    cache_path: Path = MULTI_CACHE_PATH,
    deployment: str = DEFAULT_CHAT_DEPLOYMENT,
    show_progress: bool = False,
) -> tuple[np.ndarray, list[str], bool]:
    cache = load_multi_cache(cache_path)
    prediction_lookup: dict[str, dict[str, object]] = cache.get("predictions", {})

    missing_rows: list[tuple[int, pd.Series]] = []
    for index, row in dataset.iterrows():
        cache_key = build_multi_cache_key(str(row["content_hash"]), deployment)
        if cache_key not in prediction_lookup:
            missing_rows.append((index, row))

    api_called = False
    iterator = missing_rows
    if show_progress and missing_rows:
        iterator = tqdm(missing_rows, desc="Multi-agent classification", unit="article")

    for index, row in iterator:
        result = classify_article_multi(
            title=str(row["title"]),
            text=str(row["text"]),
            deployment=deployment,
        )
        prediction_lookup[build_multi_cache_key(str(row["content_hash"]), deployment)] = result
        api_called = True
        save_multi_cache({"predictions": prediction_lookup}, cache_path)

    predictions = np.zeros(len(dataset), dtype=int)
    raw_responses = [""] * len(dataset)
    none_count = 0
    for index, row in dataset.iterrows():
        entry = prediction_lookup[build_multi_cache_key(str(row["content_hash"]), deployment)]
        label = entry["label"]
        if label is None:
            none_count += 1
            predictions[index] = 0
        else:
            predictions[index] = int(label)
        raw_responses[index] = str(entry.get("verdict_response", ""))

    if none_count > 0:
        print(f"Warning: {none_count} multi-agent responses could not be parsed as True/False (treated as False/real)")

    return predictions, raw_responses, api_called


def run_agentic_multi_model(
    model_label: str = "agentic_multi",
    dataset_path: Path | None = None,
    deployment: str = DEFAULT_CHAT_DEPLOYMENT,
    max_rows: int | None = DEFAULT_MULTI_MAX_ROWS,
    show_progress: bool = True,
) -> dict[str, object]:
    resolved_dataset_path = dataset_path or DEDUPED_OUTPUT_PATH
    full_dataset = load_modeling_dataset(resolved_dataset_path).reset_index(drop=True)

    # Split the full dataset the same way as other approaches
    random_train, random_val, random_test = split_stratified(full_dataset)
    chrono_train, chrono_val, chrono_test = split_chronological(full_dataset)

    # Sample balanced subsets from test splits only
    if max_rows is not None:
        random_test_subset = select_balanced_subset(random_test.reset_index(drop=True), max_rows=max_rows)
        chrono_test_subset = select_balanced_subset(chrono_test.reset_index(drop=True), max_rows=max_rows)
    else:
        random_test_subset = random_test.reset_index(drop=True)
        chrono_test_subset = chrono_test.reset_index(drop=True)

    # Query LLM for both test subsets (cache avoids duplicate calls)
    all_test_rows = pd.concat([random_test_subset, chrono_test_subset], ignore_index=True)
    all_test_rows = all_test_rows.drop_duplicates(subset="content_hash").reset_index(drop=True)
    _, _, api_called = get_or_create_multi_predictions(
        all_test_rows,
        cache_path=MULTI_CACHE_PATH,
        deployment=deployment,
        show_progress=show_progress,
    )

    # Get predictions for each test subset
    random_predictions, random_responses, _ = get_or_create_multi_predictions(
        random_test_subset, cache_path=MULTI_CACHE_PATH, deployment=deployment, show_progress=False,
    )
    chrono_predictions, chrono_responses, _ = get_or_create_multi_predictions(
        chrono_test_subset, cache_path=MULTI_CACHE_PATH, deployment=deployment, show_progress=False,
    )

    # Build evaluations directly (no train/val needed for agentic)
    random_evaluation = build_split_evaluation(
        name="Stratified Random Split",
        train_size=len(random_train),
        validation_size=len(random_val),
        test_targets=random_test_subset["target"].to_numpy(),
        test_predictions=random_predictions,
        test_probabilities=random_predictions.astype(float),
    )
    chrono_evaluation = build_split_evaluation(
        name="Chronological Split",
        train_size=len(chrono_train),
        validation_size=len(chrono_val),
        test_targets=chrono_test_subset["target"].to_numpy(),
        test_predictions=chrono_predictions,
        test_probabilities=chrono_predictions.astype(float),
    )

    # Save artifacts
    predictions_path = save_agentic_artifacts(
        all_test_rows, *get_or_create_multi_predictions(
            all_test_rows, cache_path=MULTI_CACHE_PATH, deployment=deployment, show_progress=False,
        )[:2], resolved_dataset_path, deployment, max_rows, model_label=model_label,
    )

    METADATA_PATH.parent.mkdir(exist_ok=True)
    METADATA_PATH.write_text(
        json.dumps(
            {
                "model_label": model_label,
                "dataset_path": resolved_dataset_path.name,
                "full_dataset_rows": int(len(full_dataset)),
                "random_test_rows": int(len(random_test_subset)),
                "chrono_test_rows": int(len(chrono_test_subset)),
                "unique_queried_rows": int(len(all_test_rows)),
                "deployment": deployment,
                "default_max_rows": DEFAULT_MULTI_MAX_ROWS,
                "run_max_rows": max_rows,
                "cache_path": MULTI_CACHE_PATH.name,
                "predictions_path": predictions_path.name,
                "feature_policy": MULTI_FEATURE_POLICY,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    metrics_payload = build_metrics_payload(
        model_name=model_label,
        dataset_path=resolved_dataset_path,
        rows_used=int(len(all_test_rows)),
        evaluations=[random_evaluation, chrono_evaluation],
        feature_policy=MULTI_FEATURE_POLICY,
    )
    metrics_path = save_evaluation_metrics(metrics_payload, ARTIFACT_DIR / f"{model_label}_metrics.json")

    return {
        "dataset_rows": len(all_test_rows),
        "dataset": all_test_rows,
        "predictions_path": predictions_path,
        "metadata_path": METADATA_PATH,
        "evaluation_results": {
            "random_evaluation": random_evaluation,
            "chronological_evaluation": chrono_evaluation,
            "metrics_payload": metrics_payload,
            "metrics_path": metrics_path,
        },
        "feature_policy": MULTI_FEATURE_POLICY,
        "api_called": api_called,
        "deployment": deployment,
        "max_rows": max_rows,
    }


if __name__ == "__main__":
    main()