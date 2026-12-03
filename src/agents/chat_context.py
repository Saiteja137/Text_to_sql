"""Token counting for the conversation context budget."""

from __future__ import annotations

import logging
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from functools import lru_cache

import tiktoken

from .groq_client import GPT_OSS_MODELS

logger = logging.getLogger(__name__)
_tokenizer_worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chat-tokenizer")


def utf8_size(text: str) -> int:
    return len(text.encode("utf-8"))


def _harmony_tokenizer() -> tiktoken.Encoding | None:
    try:
        return tiktoken.get_encoding("o200k_harmony")
    except (OSError, ValueError) as exc:
        logger.warning("GPT-OSS tokenizer unavailable; using a conservative context estimate: %s", exc)
        return None


@lru_cache(maxsize=1)
def _tokenizer_future() -> Future[tiktoken.Encoding | None]:
    return _tokenizer_worker.submit(_harmony_tokenizer)


def context_counter(model: str) -> tuple[Callable[[str], int], bool]:
    future = _tokenizer_future() if model.strip() in GPT_OSS_MODELS else None
    encoding = future.result() if future is not None and future.done() else None
    if encoding is None:
        # Count one token per UTF-8 byte when the model's tokenizer is unavailable.
        return utf8_size, True
    return lambda text: len(encoding.encode_ordinary(text)), False
