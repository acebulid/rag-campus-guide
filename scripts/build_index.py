# scripts/build_index.py
from __future__ import annotations

import asyncio
import logging
import os
from pathlib import Path
from typing import Dict, List, Tuple

from ingest.csv_ingest import load_locations_from_csv
from infra.db.vector_store import VectorStore
from infra.llm.ollama_client import OllamaClient
from infra.vision.clip_embedder import ClipEmbedder

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)


async def main():
    # 0) 读取CSV
    records = load_locations_from_csv(
        campus_text_csv=os.getenv("CAMPUS_TEXT_CSV", "campus_text.csv"),
        campus_detail_csv=os.getenv("CAMPUS_DETAIL_CSV", "campus_detail.csv"),
        campus_image_csv=os.getenv("CAMPUS_IMAGE_CSV", "campus_image.csv"),
    )
    if not records:
        raise RuntimeError("no records loaded from csv; place campus_*.csv in project root or data/")

    logger.info(f"loaded {len(records)} location records")

    # 1) 初始化客户端
    llm = OllamaClient()
    clip = ClipEmbedder()
    store = VectorStore()
    await store.connect()

    # 2) 探测维度并设置（必须与 init_db 一致）
    text_dim = len(await llm.embed_text("dimension_probe"))
    img_dim = len(clip.embed_image_bytes(_dummy_png_bytes()))
    store.detect_dims(text_dim=text_dim, image_dim=img_dim)

    # 3) 插入节点 + 建边
    text_nodes_by_label: Dict[str, List[str]] = {}
    image_nodes_by_label: Dict[str, List[str]] = {}

    # 3.1 text nodes
    for rec in records:
        label = rec.label.strip()
        if not label:
            continue

        ids: List[str] = []
        if rec.simple:
            content = f"地点：{label}\n简介：{rec.simple}"
            emb = await llm.embed_text(content)
            if emb:
                nid = await store.insert_text_node(
                    label=label,
                    content=content,
                    embedding_text=emb,
                    metadata={"field": "simple", "source": "campus_text.csv"},
                )
                ids.append(nid)

        if rec.detail:
            content = f"地点：{label}\n详情：{rec.detail}"
            emb = await llm.embed_text(content)
            if emb:
                nid = await store.insert_text_node(
                    label=label,
                    content=content,
                    embedding_text=emb,
                    metadata={"field": "detail", "source": "campus_detail.csv"},
                )
                ids.append(nid)

        if ids:
            text_nodes_by_label[label] = ids

    logger.info(f"inserted text nodes for {len(text_nodes_by_label)} labels")

    # 3.2 image nodes
    for rec in records:
        label = rec.label.strip()
        if not label or not rec.images:
            continue

        img_ids: List[str] = []
        for img_path in rec.images:
            img_path = img_path.strip()
            if not img_path:
                continue

            # 支持相对路径：优先原路径，其次 data/
            p = Path(img_path)
            if not p.exists():
                alt = Path("data") / img_path
                p = alt if alt.exists() else p

            # 先允许不存在：当作“证据指针”写库；如果存在再算 embedding
            if p.exists():
                b = p.read_bytes()
                emb_img = clip.embed_image_bytes(b)
            else:
                # 没有真实图片文件也能跑：用占位向量会让“以图搜图”失效，所以这里直接跳过
                logger.warning(f"image file not found, skip embedding & insert: {img_path}")
                continue

            # caption 先占位：后续可用 VLM 生成
            caption = f"{label} 的相关图片（用于校园导览证据）"

            nid = await store.insert_image_node(
                label=label,
                uri=str(p),
                caption=caption,
                embedding_image=emb_img,
                metadata={"source": "campus_image.csv"},
            )
            img_ids.append(nid)

        if img_ids:
            image_nodes_by_label[label] = img_ids

    logger.info(f"inserted image nodes for {len(image_nodes_by_label)} labels")

    # 3.3 edges：同 label 的 text ↔ image 全连
    edge_count = 0
    for label, t_ids in text_nodes_by_label.items():
        i_ids = image_nodes_by_label.get(label, [])
        if not i_ids:
            continue
        for tid in t_ids:
            for iid in i_ids:
                await store.upsert_edge(src_id=tid, dst_id=iid, edge_type="text-image", score=1.0)
                edge_count += 1

    logger.info(f"created edges: {edge_count}")

    await store.close()
    logger.info("build_index done")


def _dummy_png_bytes() -> bytes:
    from PIL import Image
    import io

    img = Image.new("RGB", (224,224), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


if __name__ == "__main__":
    asyncio.run(main())
