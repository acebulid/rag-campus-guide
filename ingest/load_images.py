# 读取图片 CSV 和图片目录，转成标准 ImageRecord。

from pathlib import Path
from typing import List, Optional
import csv

from domain.models import ImageRecord


def _resolve_image_path(raw_image_value: str, image_dir: str) -> Optional[str]:
    """
    把 CSV 里的 image 字段解析成真实可用的本地路径。
    兼容几种情况：
    1. 直接就是正确相对路径/绝对路径
    2. CSV 写的是 ./images/xxx.png
    3. CSV 只写文件名 xxx.png
    """
    raw = str(raw_image_value).strip()
    if not raw:
        return None

    candidates = []

    # 1) 直接按原值尝试
    candidates.append(Path(raw))

    # 2) 如果是 ./images/xxx.png，只取文件名拼到 image_dir
    raw_name = Path(raw).name
    candidates.append(Path(image_dir) / raw_name)

    # 3) 如果 raw 本身是相对路径，也尝试相对于 image_dir 的父目录去解析
    image_dir_path = Path(image_dir)
    candidates.append(image_dir_path.parent / raw)

    for p in candidates:
        if p.exists():
            return str(p.resolve())

    return None


def load_images(image_csv_path: str, image_dir: str) -> List[ImageRecord]:
    """
    读取图片 CSV，适配当前字段：
    - id
    - image
    - label
    """
    csv_path = Path(image_csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(f"图片 CSV 不存在: {image_csv_path}")

    image_dir_path = Path(image_dir)
    if not image_dir_path.exists():
        raise FileNotFoundError(f"图片目录不存在: {image_dir}")

    records: List[ImageRecord] = []

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)

        if reader.fieldnames is None:
            raise ValueError(f"图片 CSV 表头为空: {image_csv_path}")

        required_fields = {"id", "image", "label"}
        actual_fields = set(reader.fieldnames)
        missing = required_fields - actual_fields
        if missing:
            raise ValueError(
                f"图片 CSV 缺少必要字段: {missing}，当前表头: {reader.fieldnames}"
            )

        for idx, row in enumerate(reader, start=1):
            node_id = str(row.get("id", "")).strip()
            raw_image = str(row.get("image", "")).strip()
            label = str(row.get("label", "")).strip()

            if not node_id:
                node_id = f"image-{idx}"

            if not label:
                label = f"image-{idx}"

            resolved_uri = _resolve_image_path(raw_image, image_dir)
            if not resolved_uri:
                continue

            metadata = {
                "source": "image_csv",
                "row_index": idx,
                "raw_image": raw_image,
            }

            records.append(
                ImageRecord(
                    id=node_id,
                    label=label,
                    uri=resolved_uri,
                    content=None,
                    metadata=metadata,
                )
            )

    return records
