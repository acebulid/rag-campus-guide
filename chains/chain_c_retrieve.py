# chains/chain_c_retrieve.py
from __future__ import annotations

import asyncio
from typing import List, Optional, Tuple

from infra.db.vector_store import VectorStore, NodeRow


class ChainCRetrieve:
    """
    统一检索链：
      - 文本检索（nodes.embedding_text）
      - 图片检索（nodes.embedding_image）
      - 关联扩展（text->images / image->texts）
    """
    def __init__(self, store: VectorStore):
        self.store = store

    async def retrieve_from_text_embeddings(
        self,
        text_embeddings: List[List[float]],
        top_k: int,
        threshold: float
    ) -> List[NodeRow]:
        if not text_embeddings:
            return []
        tasks = [self.store.search_text(emb, top_k=top_k, threshold=threshold, type_filter="text") for emb in text_embeddings]
        batches = await asyncio.gather(*tasks, return_exceptions=True)
        out: List[NodeRow] = []
        for b in batches:
            if isinstance(b, Exception):
                continue
            out.extend(b)
        return dedupe_sort(out)

    async def retrieve_from_image_embedding(
        self,
        image_embedding: List[float],
        top_k: int,
        threshold: float
    ) -> List[NodeRow]:
        return await self.store.search_image(image_embedding, top_k=top_k, threshold=threshold, type_filter="image")

    async def expand_images_from_texts(self, text_nodes: List[NodeRow], top_k_per_text: int = 2) -> List[NodeRow]:
        ids = [n.id for n in text_nodes[:10]]
        return await self.store.expand_to_images(ids, top_k_per_text=top_k_per_text)

    async def expand_texts_from_images(self, image_nodes: List[NodeRow], top_k_per_image: int = 2) -> List[NodeRow]:
        ids = [n.id for n in image_nodes[:10]]
        return await self.store.expand_to_texts(ids, top_k_per_image=top_k_per_image)


def dedupe_sort(rows: List[NodeRow]) -> List[NodeRow]:
    # 保留最高分
    best = {}
    for r in rows:
        key = r.id
        if key not in best or r.score > best[key].score:
            best[key] = r
    return sorted(best.values(), key=lambda x: x.score, reverse=True)
