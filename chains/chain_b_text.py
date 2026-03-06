# chains/chain_b_text.py
from __future__ import annotations

from typing import List, Optional

from infra.llm.ollama_client import OllamaClient


class ChainBText:
    """
    文本提问：
      - 提取关键词（词典→LLM→兜底）
      - 生成用于检索的文本 embedding（可用关键词拼接）
    """
    def __init__(self, llm: OllamaClient):
        self.llm = llm

    async def build_query_embeddings(self, question: str) -> List[List[float]]:
        kws = await self.llm.extract_keywords(question)
        # 用 “原问题 + 关键词” 做更稳的检索 embedding
        queries: List[str] = []
        if question:
            queries.append(question.strip())
        for kw in kws:
            if kw and kw not in queries:
                queries.append(kw)

        embs: List[List[float]] = []
        for q in queries[:5]:
            emb = await self.llm.embed_text(q)
            if emb:
                embs.append(emb)
        return embs
