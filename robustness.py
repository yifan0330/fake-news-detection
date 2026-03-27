"""Robustness-check utilities: text perturbation and evaluation helpers."""

from __future__ import annotations

import random
import string

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FILLER_SENTENCES = [
    "The weather in Zurich was partly cloudy with a high of 12 degrees.",
    "Scientists recently discovered a new species of deep-sea jellyfish.",
    "Local bakery wins award for best sourdough bread three years running.",
    "A software update for the popular app was released last Tuesday.",
    "The annual kite festival attracted thousands of visitors this weekend.",
]

REWRITE_SYSTEM_PROMPT = (
    "You are an expert copy-editor. The user will give you a news article "
    "(headline + body). Rewrite the article in a noticeably different tone and "
    "sentence structure — vary vocabulary, change passive/active voice, restructure "
    "paragraphs — but preserve EVERY factual claim, name, date, and quote exactly. "
    "Return ONLY the rewritten article in this format:\n"
    "TITLE: <rewritten headline>\n"
    "TEXT: <rewritten body>"
)

DEFAULT_TRUNCATE_RATIO = 0.20
DEFAULT_TYPO_RATE = 0.05
DEFAULT_TITLE_TYPO_RATE = 0.10
DEFAULT_FILLER_COUNT = 3


# ---------------------------------------------------------------------------
# Text perturbation functions
# ---------------------------------------------------------------------------

def add_typos(text: str, rate: float = DEFAULT_TYPO_RATE, rng: random.Random | None = None) -> str:
    """Randomly swap one character in ~*rate*% of words."""
    rng = rng or random.Random(42)
    words = text.split()
    out = []
    for w in words:
        if len(w) > 2 and rng.random() < rate:
            idx = rng.randint(0, len(w) - 1)
            c = rng.choice(string.ascii_lowercase)
            w = w[:idx] + c + w[idx + 1:]
        out.append(w)
    return " ".join(out)


def insert_filler(
    text: str,
    n: int = DEFAULT_FILLER_COUNT,
    filler_sentences: list[str] | None = None,
    rng: random.Random | None = None,
) -> str:
    """Insert *n* random filler sentences at random positions."""
    rng = rng or random.Random(42)
    filler_sentences = filler_sentences or FILLER_SENTENCES
    sentences = text.split(". ")
    for _ in range(n):
        pos = rng.randint(0, len(sentences))
        sentences.insert(pos, rng.choice(filler_sentences))
    return ". ".join(sentences)


def shuffle_paragraphs(text: str, rng: random.Random | None = None) -> str:
    """Shuffle paragraph order (split on double newlines or ~3 sentence chunks)."""
    rng = rng or random.Random(42)
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    if len(paras) < 2:
        sents = text.split(". ")
        chunk = max(1, len(sents) // 3)
        paras = [". ".join(sents[i : i + chunk]) for i in range(0, len(sents), chunk)]
    rng.shuffle(paras)
    return "\n\n".join(paras)


def noisify(text: str, rng: random.Random | None = None) -> str:
    """Apply all three noise perturbations sequentially."""
    rng = rng or random.Random(42)
    t = add_typos(text, rng=rng)
    t = insert_filler(t, rng=rng)
    t = shuffle_paragraphs(t, rng=rng)
    return t


def truncate_body(text: str, ratio: float = DEFAULT_TRUNCATE_RATIO) -> str:
    """Keep the first *ratio* fraction of words from *text*."""
    words = text.split()
    n_keep = max(1, int(len(words) * ratio))
    return " ".join(words[:n_keep])


# ---------------------------------------------------------------------------
# Rewrite-response parser
# ---------------------------------------------------------------------------

def parse_rewrite_response(response: str) -> tuple[str, str]:
    """Parse an LLM rewrite response into (title, body)."""
    lines = response.strip().split("\n", 1)
    new_title = (
        lines[0].replace("TITLE:", "").strip()
        if lines[0].upper().startswith("TITLE:")
        else lines[0].strip()
    )
    new_text = ""
    if len(lines) > 1:
        body = lines[1].strip()
        if body.upper().startswith("TEXT:"):
            body = body[5:].strip()
        new_text = body
    return new_title, new_text


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------

def get_positive_proba(model, X) -> np.ndarray | None:
    """Get probability/score for the positive (fake=1) class."""
    if hasattr(model, "predict_proba"):
        p = model.predict_proba(X)
        return p[:, 1] if p.ndim == 2 else p
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return None


def eval_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute accuracy, F1, precision, recall, and ROC AUC for the fake class."""
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "F1 (fake)": f1_score(y_true, y_pred, pos_label=1),
        "Precision (fake)": precision_score(y_true, y_pred, pos_label=1),
        "Recall (fake)": recall_score(y_true, y_pred, pos_label=1),
        "ROC AUC": roc_auc_score(y_true, y_prob) if y_prob is not None else float("nan"),
    }
