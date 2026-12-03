"""Load local models once; downloading is an explicit setup operation."""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EQUIVALENCE_MODEL = "cross-encoder/quora-distilroberta-base"
logger = logging.getLogger(__name__)


def load_embedding_model(directory: str):
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(2)
    return SentenceTransformer(directory, device="cpu", local_files_only=True)


@lru_cache(maxsize=2)
def load_models(directory: str):
    root = Path(directory)
    if not all((root / name / "config.json").is_file() for name in ("embedding", "question_equivalence")):
        logger.warning("Semantic models are missing. Run python -m src.retrieval.setup. Using lexical retrieval only.")
        return None
    try:
        import torch
        from sentence_transformers import CrossEncoder

        embedding = load_embedding_model(str(root / "embedding"))
        equivalence = CrossEncoder(
            str(root / "question_equivalence"), device="cpu", local_files_only=True,
            activation_fn=torch.nn.Sigmoid(), max_length=512,
        )
        return embedding, equivalence
    except (ImportError, OSError, RuntimeError, ValueError):
        logger.exception("Semantic models could not load. Using lexical retrieval only; semantic cache reuse is disabled.")
        return None
