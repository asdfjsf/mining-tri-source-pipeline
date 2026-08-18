"""Embedding via FastEmbed (ONNX, multilingual MiniLM).

Runs fully locally — no API key. First load downloads the model (~120MB,
quantised ONNX). Endpoint selection is network-aware and multi-mirror:

1. honour ``HF_ENDPOINT`` if the user set it;
2. otherwise probe the official hub (short timeout);
3. fall back through the configured mirror list (gitee mirror first,
   then hf-mirror.com), retrying the full download per endpoint.

A probe embedding forces the download eagerly so endpoint problems surface
inside ``_load_model`` (where fallback is possible), not mid-batch.
"""

from __future__ import annotations

import logging
import os
import threading

log = logging.getLogger(__name__)

_LOCK = threading.Lock()
_MODEL = None
_OFFICIAL = "https://huggingface.co"


def _apply_endpoint(endpoint: str) -> None:
    os.environ["HF_ENDPOINT"] = endpoint
    # mirrors proxy plain HTTP/LFS only — disable the xet CAS protocol
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    try:
        import huggingface_hub.constants as hf_const

        hf_const.ENDPOINT = endpoint
        hf_const.HF_HUB_DISABLE_XET = True
    except Exception:  # noqa: BLE001
        pass


def _hub_reachable(timeout: float = 5.0) -> bool:
    import requests

    try:
        requests.head(_OFFICIAL, timeout=timeout)
        return True
    except Exception:  # noqa: BLE001
        return False


def _build_model(model_name: str, threads: int = 1):
    from fastembed import TextEmbedding

    # threads=1 by default: onnxruntime multi-threaded inference segfaults on
    # some Windows 10 builds; raise it via config on verified machines.
    model = TextEmbedding(model_name=model_name, threads=threads)
    # force download + warm-up eagerly so endpoint problems fail fast here
    list(model.embed(["warmup"]))
    return model


def _candidate_endpoints(hf_mirror) -> list[str]:
    mirrors = hf_mirror if isinstance(hf_mirror, list) else [hf_mirror]
    env = os.environ.get("HF_ENDPOINT")
    if env:  # explicit user override wins outright
        return [env] + [m for m in mirrors if m != env]
    cands = [_OFFICIAL] if _hub_reachable() else []
    for m in mirrors:
        if m and m not in cands:
            cands.append(m)
    if not cands:
        cands = [_OFFICIAL]
    return cands


def _load_model(model_name: str, hf_mirror, threads: int = 1):
    global _MODEL
    with _LOCK:
        if _MODEL is not None:
            return _MODEL
        last_exc: Exception | None = None
        for endpoint in _candidate_endpoints(hf_mirror):
            try:
                log.info("[embed] loading %s via %s", model_name, endpoint)
                _apply_endpoint(endpoint)
                _MODEL = _build_model(model_name, threads)
                return _MODEL
            except Exception as exc:  # noqa: BLE001 - try next mirror
                log.warning("[embed] endpoint %s failed: %s", endpoint, exc)
                last_exc = exc
        raise RuntimeError(f"all embedding endpoints failed; last error: {last_exc}")


def embed_texts(texts: list[str], model_name: str, hf_mirror, batch_size: int = 64, threads: int = 1) -> list[list[float]]:
    model = _load_model(model_name, hf_mirror, threads)
    out: list[list[float]] = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        out.extend([list(v) for v in model.embed(chunk)])
    return out


class FastEmbedFunction:
    """ChromaDB-compatible embedding function wrapping FastEmbed."""

    def __init__(self, model_name: str, hf_mirror, batch_size: int = 64, threads: int = 1) -> None:
        self.model_name = model_name
        self.hf_mirror = hf_mirror
        self.batch_size = batch_size
        self.threads = threads

    def __call__(self, input: list[str]) -> list[list[float]]:  # noqa: A002 - chroma API
        return embed_texts(input, self.model_name, self.hf_mirror, self.batch_size, self.threads)
