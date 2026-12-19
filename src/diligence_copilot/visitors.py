"""Shares the language model fairly, so one visitor can't keep everyone else from asking."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager


class TooManyQuestions(Exception):
    def __init__(self, message: str, retry_after: int) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class Visitors:
    """One question at a time per address, and ``limit`` in any stretch of ``seconds``."""

    def __init__(
        self, limit: int = 20, seconds: float = 600, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._limit = limit
        self._seconds = seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._asking: set[str] = set()
        self._asked: dict[str, list[float]] = {}

    @contextmanager
    def asking(self, address: str) -> Iterator[None]:
        with self._lock:
            now = self._clock()
            start = now - self._seconds
            self._asked = {a: times for a, times in self._asked.items() if times[-1] > start}
            recent = [at for at in self._asked.get(address, []) if at > start]
            if address in self._asking:
                raise TooManyQuestions("Your last question is still being answered.", 10)
            if len(recent) >= self._limit:
                wait = int(recent[0] - start) + 1
                minutes = -(-wait // 60)
                raise TooManyQuestions(
                    f"You have asked {self._limit} questions in a short time. Try again in {minutes} min.",
                    wait,
                )
            self._asking.add(address)
            self._asked[address] = [*recent, now]
        try:
            yield
        finally:
            with self._lock:
                self._asking.discard(address)
