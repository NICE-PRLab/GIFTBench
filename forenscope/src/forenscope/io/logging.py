"""Append-only JSONL experiment logging."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping


class JSONLLogger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, values: Mapping[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(dict(values), ensure_ascii=False, default=str) + "\n")

    def close(self) -> None:
        return None
