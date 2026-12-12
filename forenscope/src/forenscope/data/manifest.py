"""Portable JSON/JSONL manifest loading."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional


@dataclass(frozen=True)
class ManifestRecord:
    image: str
    mask: Optional[str] = None
    label: Optional[int] = None
    split: Optional[str] = None
    domain: Optional[str] = None
    sample_id: Optional[str] = None

    @classmethod
    def from_mapping(cls, row: Mapping[str, Any]) -> "ManifestRecord":
        image = row.get("image")
        if image is None:
            raise ValueError("manifest row must contain an image field")
        return cls(
            image=str(image),
            mask=None if row.get("mask") is None else str(row["mask"]),
            label=None if row.get("label") is None else int(row["label"]),
            split=None if row.get("split") is None else str(row["split"]),
            domain=None if row.get("domain") is None else str(row["domain"]),
            sample_id=None if row.get("id") is None else str(row["id"]),
        )

    def to_dict(self) -> Dict[str, Any]:
        row = asdict(self)
        row["id"] = row.pop("sample_id")
        return row


def load_manifest(path: str | Path, split: Optional[str] = None) -> List[ManifestRecord]:
    manifest_path = Path(path)
    if manifest_path.suffix.lower() == ".jsonl":
        rows = []
        with manifest_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    rows.append(ManifestRecord.from_mapping(json.loads(line)))
                except (TypeError, ValueError, json.JSONDecodeError) as exc:
                    raise ValueError(f"invalid manifest row {line_number} in {path}") from exc
    else:
        with manifest_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, Mapping):
            payload = payload.get("items", payload.get("records", payload))
        if not isinstance(payload, list):
            raise ValueError("JSON manifest must be a list or contain an items/records list")
        rows = [ManifestRecord.from_mapping(row) for row in payload]
    if split is not None:
        rows = [row for row in rows if row.split == split]
    return rows


def write_jsonl(records: Iterable[ManifestRecord], path: str | Path) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
