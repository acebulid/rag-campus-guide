# ingest/csv_ingest.py
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class LocationRecord:
    label: str
    simple: str = ""
    detail: str = ""
    images: List[str] = None

    def __post_init__(self):
        if self.images is None:
            self.images = []


def _resolve_csv_path(name: str) -> Optional[Path]:
    p = Path(name)
    if p.exists():
        return p
    alt = Path("data") / name
    return alt if alt.exists() else None


def load_locations_from_csv(
    campus_text_csv: str = "campus_text.csv",
    campus_detail_csv: str = "campus_detail.csv",
    campus_image_csv: str = "campus_image.csv",
) -> List[LocationRecord]:
    text_path = _resolve_csv_path(campus_text_csv)
    detail_path = _resolve_csv_path(campus_detail_csv)
    image_path = _resolve_csv_path(campus_image_csv)

    by_label: Dict[str, LocationRecord] = {}

    def ensure(label: str) -> LocationRecord:
        if label not in by_label:
            by_label[label] = LocationRecord(label=label)
        return by_label[label]

    if detail_path:
        with detail_path.open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                label = (r.get("label") or "").strip()
                if not label:
                    continue
                ensure(label).detail = (r.get("detail") or "").strip()

    if text_path:
        with text_path.open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                label = (r.get("label") or "").strip()
                if not label:
                    continue
                ensure(label).simple = (r.get("simple") or "").strip()

    if image_path:
        with image_path.open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                label = (r.get("label") or "").strip()
                img = (r.get("image") or "").strip()
                if not label or not img:
                    continue
                ensure(label).images.append(img)

    return list(by_label.values())
