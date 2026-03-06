# services/query_service.py
from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass
from typing import Optional, Tuple

from chains.router import ChainRouter
from domain.schemas import OutputMode, QueryRequest, QueryResponse
from infra.llm.ollama_client import OllamaClient
from utils.format_utils import build_llm_context

logger = logging.getLogger(__name__)


class TTLCache:
    """
    简单进程内 TTL 缓存（满足“历史提问记录暂时缓存”）。
    key -> (expire_ts, value)
    """
    def __init__(self, ttl_s: int = 3600, max_items: int = 2000):
        self.ttl_s = ttl_s
        self.max_items = max_items
        self._store = {}

    def get(self, key: str):
        item = self._store.get(key)
        if not item:
            return None
        expire, val = item
        if time.time() > expire:
            self._store.pop(key, None)
            return None
        return val

    def set(self, key: str, val):
        if len(self._store) >= self.max_items:
            # 简单淘汰：删一个最早的
            k = next(iter(self._store.keys()))
            self._store.pop(k, None)
        self._store[key] = (time.time() + self.ttl_s, val)


@dataclass
class QueryServiceConfig:
    cache_ttl_s: int = 3600
    cache_max_items: int = 2000


class QueryService:
    def __init__(self, router: ChainRouter, llm: OllamaClient, cfg: Optional[QueryServiceConfig] = None):
        self.router = router
        self.llm = llm
        self.cfg = cfg or QueryServiceConfig()
        self.cache = TTLCache(ttl_s=self.cfg.cache_ttl_s, max_items=self.cfg.cache_max_items)

    def _cache_key(self, req: QueryRequest) -> str:
        h = hashlib.sha256()
        h.update((req.text or "").strip().encode("utf-8"))
        if req.image_bytes:
            h.update(req.image_bytes[:4096])  # 只取前 4KB 参与 key（足够区分）
        h.update(req.output_mode.value.encode("utf-8"))
        return h.hexdigest()

    async def answer(self, req: QueryRequest) -> QueryResponse:
        # cache-first（暂存型历史）
        key = self._cache_key(req)
        cached = self.cache.get(key)
        if cached:
            cached.cache_hit = True
            return cached

        evidence = await self.router.retrieve(req)

        # 输出模式选择
        if req.output_mode == OutputMode.IMAGE:
            resp = QueryResponse(
                output_mode=req.output_mode,
                text=None,
                images=evidence.image_evidence,
                evidence=evidence,
                cache_hit=False,
            )
            self.cache.set(key, resp)
            return resp

        # TEXT or BOTH：需要文字回答
        context = build_llm_context(
            text_evidence=[e.__dict__ for e in evidence.text_evidence],
            image_evidence=[e.__dict__ for e in evidence.image_evidence],
        )

        question = (req.text or "").strip()
        if not question and req.image_bytes:
            # 纯图片提问时，默认问题模板（可用于论文演示）
            question = "请识别这张校园图片对应的位置，并给出简要介绍与到达方式。"

        prompt = f"""你是一个校园导览助手。根据提供的证据回答用户问题。
要求：
- 不要编造证据中不存在的具体事实（如楼层、号码），除非证据里明确提到
- 优先输出：位置判断/名称 -> 关键特征 -> 如何到达（如果证据支持） -> 注意事项
- 若证据不足，明确说明“不确定”并建议用户补充信息

【用户问题】
{question}

【检索证据】
{context}

请输出最终回答："""

        answer_text = await self.llm.generate(prompt)

        if req.output_mode == OutputMode.TEXT:
            resp = QueryResponse(
                output_mode=req.output_mode,
                text=answer_text,
                images=[],
                evidence=evidence,
                cache_hit=False,
            )
        else:
            resp = QueryResponse(
                output_mode=req.output_mode,
                text=answer_text,
                images=evidence.image_evidence,
                evidence=evidence,
                cache_hit=False,
            )

        self.cache.set(key, resp)
        return resp
