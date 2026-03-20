# 这是唯一的业务服务层。

# 它负责：

# （一）search_by_text  
# （二）search_by_image  
# （三）hybrid_search  

# 现在链路是：

# 文本 / 图片
# ↓
# RetrievalService
# ↓
# ClipEmbedder
# ↓
# VectorStore
# ↓
# PostgreSQL (pgvector)

from __future__ import annotations

from typing import List, Optional

from config.settings import settings
from domain.models import SearchResult
from infra.db.vector_store import VectorStore
from infra.vision.clip_embedder import ClipEmbedder


class RetrievalService:
    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        embedder: Optional[ClipEmbedder] = None,
    ):
        self.store = vector_store or VectorStore()
        self.embedder = embedder or ClipEmbedder()
        self.default_top_k = settings.DEFAULT_TOP_K

    def _resolve_top_k(self, top_k: Optional[int]) -> int:
        final_top_k = top_k if top_k is not None else self.default_top_k
        if final_top_k <= 0:
            raise ValueError("top_k 必须大于 0")
        return final_top_k

    async def search_by_text(
        self,
        text: str,
        top_k: Optional[int] = None,
        node_type: Optional[str] = None,
        score_threshold: Optional[float] = None,
    ) -> List[SearchResult]:
        if not isinstance(text, str):
            raise TypeError("text 必须是字符串")
        if not text.strip():
            raise ValueError("text 不能为空")

        final_top_k = self._resolve_top_k(top_k)
        query_embedding = self.embedder.embed_text(text)

        return await self.store.search_similar(
            query_embedding=query_embedding,
            top_k=final_top_k,
            node_type=node_type,
            score_threshold=score_threshold,
        )

    async def search_by_image(
        self,
        image_path: Optional[str] = None,
        image_bytes: Optional[bytes] = None,
        top_k: Optional[int] = None,
        node_type: Optional[str] = None,
        score_threshold: Optional[float] = None,
    ) -> List[SearchResult]:
        if image_path is None and image_bytes is None:
            raise ValueError("image_path 和 image_bytes 不能同时为空")

        final_top_k = self._resolve_top_k(top_k)

        if image_path is not None:
            if not isinstance(image_path, str):
                raise TypeError("image_path 必须是字符串")
            if not image_path.strip():
                raise ValueError("image_path 不能为空")
            query_embedding = self.embedder.embed_image_path(image_path)
        else:
            if not image_bytes:
                raise ValueError("image_bytes 不能为空")
            query_embedding = self.embedder.embed_image_bytes(image_bytes)

        return await self.store.search_similar(
            query_embedding=query_embedding,
            top_k=final_top_k,
            node_type=node_type,
            score_threshold=score_threshold,
        )

    async def hybrid_search(
        self,
        text: Optional[str] = None,
        image_path: Optional[str] = None,
        image_bytes: Optional[bytes] = None,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
    ) -> List[SearchResult]:
        final_top_k = self._resolve_top_k(top_k)

        if text and text.strip():
            return await self.search_by_text(
                text=text,
                top_k=final_top_k,
                node_type=None,
                score_threshold=score_threshold,
            )

        if image_path is not None or image_bytes is not None:
            return await self.search_by_image(
                image_path=image_path,
                image_bytes=image_bytes,
                top_k=final_top_k,
                node_type=None,
                score_threshold=score_threshold,
            )

        raise ValueError("text / image 至少提供一个")

    # =========================
    # 下面是你当前项目真正要直接用的 5 类检索
    # =========================

    async def search_all_by_text(
        self,
        text: str,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
    ) -> List[SearchResult]:
        return await self.search_by_text(
            text=text,
            top_k=top_k,
            node_type=None,
            score_threshold=score_threshold,
        )

    async def search_images_by_text(
        self,
        text: str,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
    ) -> List[SearchResult]:
        return await self.search_by_text(
            text=text,
            top_k=top_k,
            node_type="image",
            score_threshold=score_threshold,
        )

    async def search_texts_by_text(
        self,
        text: str,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
    ) -> List[SearchResult]:
        return await self.search_by_text(
            text=text,
            top_k=top_k,
            node_type="text",
            score_threshold=score_threshold,
        )

    async def search_images_by_image(
        self,
        image_path: Optional[str] = None,
        image_bytes: Optional[bytes] = None,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
    ) -> List[SearchResult]:
        return await self.search_by_image(
            image_path=image_path,
            image_bytes=image_bytes,
            top_k=top_k,
            node_type="image",
            score_threshold=score_threshold,
        )

    async def search_texts_by_image(
        self,
        image_path: Optional[str] = None,
        image_bytes: Optional[bytes] = None,
        top_k: Optional[int] = None,
        score_threshold: Optional[float] = None,
    ) -> List[SearchResult]:
        return await self.search_by_image(
            image_path=image_path,
            image_bytes=image_bytes,
            top_k=top_k,
            node_type="text",
            score_threshold=score_threshold,
        )
