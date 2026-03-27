"""OpenAI client helpers for embeddings and chat completions."""

from __future__ import annotations

import os
from typing import Any
from typing import Iterable
from typing import Sequence

from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm

load_dotenv()  # reads .env file in project root


# OpenAI configuration — set OPENAI_API_KEY in your environment
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
OPENAI_CHAT_MODEL = os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini")

# Backward-compatible aliases used by other modules
AZURE_OPENAI_EMBEDDING_DEPLOYMENT = OPENAI_EMBEDDING_MODEL
AZURE_OPENAI_CHAT_DEPLOYMENT = OPENAI_CHAT_MODEL


def build_openai_client() -> OpenAI:
    return OpenAI()  # uses OPENAI_API_KEY env var automatically


def batched(items: list[str], batch_size: int) -> Iterable[list[str]]:
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def get_embeddings(
    texts: list[str],
    batch_size: int = 16,
    show_progress: bool = False,
    progress_desc: str = "Generating embeddings",
) -> list[list[float]]:
    client = build_openai_client()
    embeddings: list[list[float]] = []

    batches = list(batched(texts, batch_size))
    iterator = batches
    if show_progress:
        iterator = tqdm(batches, desc=progress_desc, unit="batch")

    for batch in iterator:
        response = client.embeddings.create(
            input=batch,
            model=OPENAI_EMBEDDING_MODEL,
        )
        ordered = sorted(response.data, key=lambda item: item.index)
        embeddings.extend(item.embedding for item in ordered)

    return embeddings


def get_chat_completion(
    messages: Sequence[dict[str, Any]],
    model: str = OPENAI_CHAT_MODEL,
    max_completion_tokens: int = 16384,
    **kwargs: Any,
) -> str:
    client = build_openai_client()
    response = client.chat.completions.create(
        messages=list(messages),
        max_completion_tokens=max_completion_tokens,
        model=model,
        **kwargs,
    )

    choice = response.choices[0]
    if choice.finish_reason == "content_filter":
        raise RuntimeError("Response filtered by content management policy")
    return choice.message.content or ""


def get_chat_response(
    user_prompt: str,
    system_prompt: str = "You are a helpful assistant.",
    model: str = OPENAI_CHAT_MODEL,
    max_completion_tokens: int = 16384,
    **kwargs: Any,
) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]
    return get_chat_completion(
        messages=messages,
        model=model,
        max_completion_tokens=max_completion_tokens,
        **kwargs,
    )


def main() -> None:
    embeddings = get_embeddings(["first phrase", "second phrase", "third phrase"])
    for index, embedding in enumerate(embeddings):
        length = len(embedding)
        print(
            f"data[{index}]: length={length}, "
            f"[{embedding[0]}, {embedding[1]}, ..., {embedding[length - 2]}, {embedding[length - 1]}]"
        )


if __name__ == "__main__":
    main()