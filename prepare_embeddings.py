"""Prepare and persist OpenAI embeddings for the full modeling dataset."""

from __future__ import annotations

from embedding_model import prepare_full_dataset_embeddings


def main() -> None:
    results = prepare_full_dataset_embeddings(show_progress=True)
    print(f"Prepared embeddings for {results['dataset_rows']:,} rows")
    print(f"Embedding dimensions: {results['embedding_dimensions']}")
    print(f"Saved embedding matrix to: {results['embedding_path'].name}")
    print(f"Saved embedding cache to: {results['cache_path'].name}")
    print(f"OpenAI embedding API called: {results['api_called']}")


if __name__ == "__main__":
    main()