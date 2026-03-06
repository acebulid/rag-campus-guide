# chains/chain_a_image.py
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

from infra.llm.ollama_client import OllamaClient
from infra.vision.clip_embedder import ClipEmbedder


@dataclass
class ImageQueryFeatures:
    image_embedding: List[float]
    caption: str
    caption_embedding: List[float]


class ChainAImage:
    """
    图片提问：
      - CLIP 图片 embedding（以图搜图）
      - 可选：生成 caption（可解释）+ caption embedding（语义检索）
    """
    def __init__(self, clip: ClipEmbedder, llm: OllamaClient):
        self.clip = clip
        self.llm = llm

    async def extract_features(self, image_bytes: bytes, use_caption: bool = True) -> ImageQueryFeatures:
        image_emb = self.clip.embed_image_bytes(image_bytes)

        caption = ""
        caption_emb: List[float] = []
        if use_caption:
            # 这里给一个轻量可解释 caption prompt；你接 VLM 时替换 llm.caption_image 即可
            prompt = "请用一句话描述这张校园图片（可能包含建筑、路标、入口、广场等），输出简短中文描述："
            caption = await self.llm.caption_image(prompt)
            if caption:
                caption_emb = await self.llm.embed_text(caption)

        return ImageQueryFeatures(
            image_embedding=image_emb,
            caption=caption,
            caption_embedding=caption_emb
        )
