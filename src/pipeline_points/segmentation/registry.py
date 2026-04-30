from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pipeline_points.segmentation.ports import MethodAdapter

MethodBuilder = Callable[[dict[str, Any]], MethodAdapter]


class MethodRegistry:
    def __init__(self) -> None:
        self._builders: dict[str, MethodBuilder] = {}

    def register(self, name: str, builder: MethodBuilder) -> None:
        key = name.strip().lower()
        if not key:
            raise ValueError("method name must not be empty")
        if key in self._builders:
            raise ValueError(f"method {key!r} already registered")
        self._builders[key] = builder

    def create(self, name: str, config: dict[str, Any]) -> MethodAdapter:
        key = name.strip().lower()
        if key not in self._builders:
            supported = ", ".join(sorted(self._builders))
            raise ValueError(f"unknown method {name!r}; supported: {supported}")
        return self._builders[key](config)

    def supported_methods(self) -> list[str]:
        return sorted(self._builders)

