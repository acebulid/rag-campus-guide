# 读取文本 CSV，转成标准 TextRecord。

from pathlib import Path
from typing import List
import csv

from domain.models import TextRecord


def load_texts(text_csv_path: str) -> List[TextRecord]:
    """
    读取文本 CSV，适配当前字段：
    - id
    - simple
    - label
    """
    path = Path(text_csv_path)
    if not path.exists():
        raise FileNotFoundError(f"文本 CSV 不存在: {text_csv_path}")

    records: List[TextRecord] = []

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)

        if reader.fieldnames is None:
            raise ValueError(f"文本 CSV 表头为空: {text_csv_path}")

        required_fields = {"id", "simple", "label"}
        actual_fields = set(reader.fieldnames)
        missing = required_fields - actual_fields
        if missing:
            raise ValueError(
                f"文本 CSV 缺少必要字段: {missing}，当前表头: {reader.fieldnames}"
            )

        for idx, row in enumerate(reader, start=1):
            node_id = str(row.get("id", "")).strip()
            content = str(row.get("simple", "")).strip()
            label = str(row.get("label", "")).strip()

            if not node_id:
                node_id = f"text-{idx}"

            if not label:
                label = f"text-{idx}"

            if not content:
                continue

            metadata = {
                "source": "text_csv",
                "row_index": idx,
            }

            records.append(
                TextRecord(
                    id=node_id,
                    label=label,
                    content=content,
                    metadata=metadata,
                )
            )

    return records
