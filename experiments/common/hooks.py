from __future__ import annotations

from collections.abc import Iterator

import torch


class HookHandleGroup:
    """Own a group of PyTorch hook handles and remove them together."""

    def __init__(self) -> None:
        self._handles: list[torch.utils.hooks.RemovableHandle] = []

    def add(self, handle: torch.utils.hooks.RemovableHandle) -> torch.utils.hooks.RemovableHandle:
        self._handles.append(handle)
        return handle

    append = add

    def remove_all(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def clear(self) -> None:
        self.remove_all()

    def __iter__(self) -> Iterator[torch.utils.hooks.RemovableHandle]:
        return iter(self._handles)

    def __len__(self) -> int:
        return len(self._handles)

    def __enter__(self) -> "HookHandleGroup":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.remove_all()
        return False

