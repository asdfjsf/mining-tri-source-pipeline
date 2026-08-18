"""Collector interface."""

from __future__ import annotations

import abc

from ..models import Record


class Collector(abc.ABC):
    """A collector turns one upstream site into a stream of Records."""

    name: str = "base"

    @abc.abstractmethod
    def collect(self) -> list[Record]:
        """Fetch and return normalised records (never raises on network errors)."""
