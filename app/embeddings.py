"""Turning text into vectors with the multilingual E5 model.

Both ingestion (Phase 2) and retrieval (Phase 3) use this module, so the
documents and the questions are always embedded the same way.

Two E5-specific rules:
1. Prefixes: E5 was trained with "passage: " in front of documents and
   "query: " in front of questions. Leaving them out noticeably hurts search.
2. Normalisation: we scale every vector to length 1. Then cosine similarity is
   just a dot product, and pgvector's cosine distance (<=>) behaves nicely.
"""

from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import get_settings

# Must match `vector(384)` in sql/schema.sql.
EMBEDDING_DIM = 384


@lru_cache(maxsize=1)
def get_model() -> SentenceTransformer:
    """Load the model once and reuse it (loading takes a few seconds).

    The first call downloads the model (~470 MB) into ~/.cache/huggingface.
    """
    model = SentenceTransformer(get_settings().embedding_model)
    dim = model.get_embedding_dimension()
    if dim != EMBEDDING_DIM:
        # Catch a config mistake early instead of failing on the first INSERT.
        raise RuntimeError(
            f"Model outputs {dim}-dim vectors but the database expects {EMBEDDING_DIM}. "
            "Change EMBEDDING_MODEL or the vector(...) size in the schema."
        )
    return model


def embed_passages(texts: list[str], batch_size: int = 32) -> np.ndarray:
    """Embed document chunks. Returns an array of shape (len(texts), 384)."""
    return get_model().encode(
        [f"passage: {t}" for t in texts],
        batch_size=batch_size,  # process 32 chunks at a time to limit memory use
        normalize_embeddings=True,
        convert_to_numpy=True,
    )


def embed_query(text: str) -> np.ndarray:
    """Embed a user question. Returns an array of shape (384,)."""
    return get_model().encode(
        f"query: {text}", normalize_embeddings=True, convert_to_numpy=True
    )


def token_spans(text: str) -> list[tuple[int, int]]:
    """Split `text` with the model's own tokenizer.

    Returns one (start, end) character position per token, so the chunker can
    count tokens exactly AND cut the original text without changing it.
    """
    encoded = get_model().tokenizer(
        text,
        add_special_tokens=False,       # no <s> </s>, we only want real tokens
        return_offsets_mapping=True,    # gives the (start, end) positions
        verbose=False,                  # silence the "longer than 512" warning;
                                        # we're only counting, not embedding
    )
    return [tuple(span) for span in encoded["offset_mapping"]]
