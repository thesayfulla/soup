"""A small stable priority queue keyed by ``policy.priority_key``."""

from __future__ import annotations

import heapq
import itertools
from collections.abc import Iterator
from typing import Generic, TypeVar

T = TypeVar("T")


class PriorityQueue(Generic[T]):
    def __init__(self) -> None:
        self._heap: list[tuple[tuple, int, T]] = []
        self._counter = itertools.count()

    def push(self, key: tuple, item: T) -> None:
        heapq.heappush(self._heap, (key, next(self._counter), item))

    def peek(self) -> T | None:
        return self._heap[0][2] if self._heap else None

    def pop(self) -> T:
        return heapq.heappop(self._heap)[2]

    def __len__(self) -> int:
        return len(self._heap)

    def __iter__(self) -> Iterator[T]:
        return (item for _, _, item in sorted(self._heap))
