"""Embedding via FastEmbed (ONNX, multilingual MiniLM).

Runs fully locally — no API key. First load downloads the model from the
HuggingFace hub; if that fails (common on CN networks) we transparently retry
against the hf-mirror.com endpoint.
"""

from __future__ import annotations

import logging
import os
import threading

log = logging.getLogger(__name__)

_LOCK = threading.Lock()
_MODEL = None


def _load_model(model_name: str, hf_mirror: str):
    global _MODEL
    with _LOCK:
        if _MODEL is not None:
            return _MODEL
        from fastembed import TextEmbedding

        try:
            log.info("[embed] loading model %s (hub: default)", model_name)
            _MODEL = TextEmbedding(model_name=model_name)
            return _MODEL
        except Exception as exc:  # noqa: BLE001 - network fallback path
            log.warning("[embed] default hub failed (%s); retrying via %s", exc, hf_mirror)
            os.environ["HF_ENDPOINT"] = hf_mirror
            try:
                import huggingface_hub.constants as hf_const

                hf_const.ENDPOINT = hf_mirror
            except Exception:  # noqa: BLE001
                pass
            _MODEL = TextEmbedding(model_name=model_name)
            return _MODEL


def embed_texts(texts: list[str], model_name: str, hf_mirror: str, batch_size: int = 64) -> list[list[float]]:
    model = _load_model(model_name, hf_mirror)
    out: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        out.extend([list(v) for v in model.embed(chunk)])
    return out


class FastEmbedFunction:
    """ChromaDB-compatible embedding function wrapping FastEmbed."""

    def __init__(self, model_name: str, hf_mirror: str, batch_size: int = 64) -> None:
        self.model_name = model_name
        self.hf_mirror = hf_mirror
        self.batch_size = batch_size

    def __call__(self, input: list[str]) -> list[list[float]]:  # noqa: A002 - chroma API
        return embed_texts(input, self.model_name, self.hf_mirror, self.batch_size)
