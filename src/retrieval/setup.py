"""Download local matching models once: python -m src.retrieval.setup."""

from pathlib import Path
from tempfile import TemporaryDirectory

from ..config.settings import load_settings
from .models import EMBEDDING_MODEL, EQUIVALENCE_MODEL


def main() -> None:
    from sentence_transformers import CrossEncoder, SentenceTransformer

    root = Path(load_settings()["SEMANTIC_MODEL_PATH"])
    root.mkdir(parents=True, exist_ok=True)
    # Keep only the runnable model copies; do not retain duplicate download caches.
    with TemporaryDirectory(prefix="download-", dir=root) as cache:
        for name, model_id, loader in (
            ("embedding", EMBEDDING_MODEL, SentenceTransformer),
            ("question_equivalence", EQUIVALENCE_MODEL, CrossEncoder),
        ):
            destination = root / name
            if all((destination / file).is_file() for file in ("config.json", "model.safetensors", "tokenizer.json")):
                continue
            loader(model_id, cache_folder=cache).save_pretrained(str(destination))
    print(f"Semantic retrieval models are ready in {root}. Restart the backend to load them.")


if __name__ == "__main__":
    main()
