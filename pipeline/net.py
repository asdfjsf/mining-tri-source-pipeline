"""HTTP session with retry/backoff, per-host politeness delay and browser UA.

Collectors never call ``requests`` directly — they go through :class:`Net`,
which gives uniform timeout/retry behaviour and a single knob for crawl rate.
"""

from __future__ import annotations

import logging
import random
import threading
import time
from urllib.parse import urlparse

import requests

log = logging.getLogger(__name__)


class Net:
    def __init__(
        self,
        user_agent: str,
        timeout_sec: float = 30,
        retries: int = 3,
        backoff_base_sec: float = 2.0,
        crawl_delay_sec: float = 1.0,
    ) -> None:
        self.timeout = timeout_sec
        self.retries = retries
        self.backoff_base = backoff_base_sec
        self.crawl_delay = crawl_delay_sec
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": user_agent,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
            }
        )
        self._last_fetch: dict[str, float] = {}
        self._lock = threading.Lock()

    def _polite_wait(self, url: str) -> None:
        host = urlparse(url).netloc
        with self._lock:
            last = self._last_fetch.get(host, 0.0)
            wait = self.crawl_delay - (time.monotonic() - last)
            if wait > 0:
                time.sleep(wait)
            self._last_fetch[host] = time.monotonic()

    def get(self, url: str, **kwargs) -> requests.Response | None:
        """GET with exponential backoff + jitter. Returns None when exhausted."""
        kwargs.setdefault("timeout", self.timeout)
        for attempt in range(self.retries):
            self._polite_wait(url)
            try:
                resp = self.session.get(url, **kwargs)
                if resp.status_code == 200:
                    return resp
                if resp.status_code in (404, 410):  # gone for good — no retry
                    return None
                log.warning("HTTP %s for %s (attempt %d)", resp.status_code, url, attempt + 1)
            except requests.RequestException as exc:
                log.warning("request error for %s: %s (attempt %d)", url, exc, attempt + 1)
            sleep_s = self.backoff_base * (2**attempt) + random.uniform(0, 0.5)
            time.sleep(sleep_s)
        return None

    def get_text(self, url: str, encoding: str | None = None) -> str | None:
        resp = self.get(url)
        if resp is None:
            return None
        if encoding:
            resp.encoding = encoding
        elif resp.encoding is None or resp.encoding.lower() == "iso-8859-1":
            resp.encoding = resp.apparent_encoding or "utf-8"
        return resp.text
