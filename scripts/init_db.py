# scripts/init_db.py
from __future__ import annotations

import asyncio
import logging
import os

from infra.db.vector_store import VectorStore
from infra.llm.ollama_client import OllamaClient
from infra.vision.clip_embedder import ClipEmbedder

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)


async def main():
    # 1) 初始化客户端
    llm = OllamaClient()
    clip = ClipEmbedder()
    store = VectorStore()

    # 2) 探测维度
    text_emb = await llm.embed_text("dimension_probe")
    if not text_emb:
        raise RuntimeError("failed to probe text embedding dim (ollama embed_text returned empty)")
    text_dim = len(text_emb)

    img_emb = clip.embed_image_bytes(_dummy_png_bytes())
    if not img_emb:
        raise RuntimeError("failed to probe image embedding dim (clip returned empty)")
    img_dim = len(img_emb)

    logger.info(f"detected dims: text_dim={text_dim}, image_dim={img_dim}")

    # 3) 连接DB并建表
    await store.connect()
    store.detect_dims(text_dim=text_dim, image_dim=img_dim)

    drop = os.getenv("DB_DROP_EXISTING", "1").strip() in ("1", "true", "True", "yes", "YES")
    await store.create_tables(drop_existing=drop)

    await store.close()
    logger.info("init_db done")


def _dummy_png_bytes() -> bytes:
    """
    生成一个 1x1 PNG 的 bytes，用于 CLIP 维度探测。
    """
    from PIL import Image
    import io

    img = Image.new("RGB", (224, 224), color=(255, 255, 255))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


if __name__ == "__main__":
    asyncio.run(main())
