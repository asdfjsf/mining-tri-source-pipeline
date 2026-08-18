"""Embedding via FastEmbed (ONNX, multilingual MiniLM).

Runs fully locally — no API key. First load downloads the model (~470MB).
Endpoint selection is network-aware: we probe huggingface.co with a short
timeout and, when unreachable (common on CN networks), switch to the
hf-mirror.com endpoint BEFORE any download starts. A probe embedding forces
the download eagerly so failures surface here, not mid-batch.
"""

from __future__ import annotations

import logging
import os
import threading

log = logging.getLogger(__name__)

_LOCK = threading.Lock()
_MODEL = None


def _apply_endpoint(endpoint: str) -> None:
    os.environ["HF_ENDPOINT"] = endpoint
    try:
        import huggingface_hub.constants as hf_const

        hf_const.ENDPOINT = endpoint
    except Exception:  # noqa: BLE001
        pass


def _hub_reachable(timeout: float = 5.0) -> bool:
    import requests

    try:
        requests.head("https://huggingface.co", timeout=timeout)
        return True
    except Exception:  # noqa: BLE001
        return False


def _build_model(model_name: str):
    from fastembed import TextEmbedding

    model = TextEmbedding(model_name=model_name)
    # force download + warm-up eagerly so endpoint problems fail fast here
    list(model.embed(["warmup"]))
    return model


def _load_model(model_name: str, hf_mirror: str):
    global _MODEL
    with _LOCK:
        if _MODEL is not None:
            return _MODEL
        if not os.environ.get("HF_ENDPOINT") and not _hub_reachable():
            log.warning("[embed] huggingface.co unreachable; using %s", hf_mirror)
            _apply_endpoint(hf_mirror)
        try:
            log.info("[embed] loading model %s", model_name)
            _MODEL = _build_model(model_name)
            return _MODEL
        except Exception as exc:  # noqa: BLE001 - endpoint fallback
            log.warning("[embed] load failed (%s); retrying via %s", exc, hf_mirror)
            _apply_endpoint(hf_mirror)
            _MODEL = _build_model(model_name)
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
