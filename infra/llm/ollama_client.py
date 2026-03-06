# infra/llm/ollama_client.py
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

import aiohttp

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def load_reference_keywords() -> List[str]:
    """
    参考关键词来源优先级：
    1) config/locations.yaml (locations: [{name, aliases[]}])
    2) campus_*.csv 的 label 列（根目录或 data/ 下）
    3) 默认兜底列表
    """
    default_keywords = [
        "首都师范大学", "校门", "校训石", "主楼", "图书馆",
        "理科楼", "学生活动中心", "操场", "食堂", "大成广场"
    ]

    # 1) yaml
    cfg_path = Path("config") / "locations.yaml"
    try:
        import yaml  # PyYAML
        if cfg_path.exists():
            data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            locs = data.get("locations", [])
            kws: List[str] = []
            for loc in locs:
                if not isinstance(loc, dict):
                    continue
                name = (loc.get("name") or "").strip()
                if name:
                    kws.append(name)
                aliases = loc.get("aliases") or []
                if isinstance(aliases, list):
                    for a in aliases:
                        a = (a or "").strip()
                        if a:
                            kws.append(a)
            kws = list(dict.fromkeys(kws))
            if kws:
                return kws
    except Exception as e:
        logger.warning(f"load locations.yaml failed: {e}")

    # 2) csv labels
    try:
        import csv
        labels: List[str] = []
        candidates = ["campus_detail.csv", "campus_text.csv", "campus_image.csv"]
        for fn in candidates:
            p = Path(fn)
            if not p.exists():
                alt = Path("data") / fn
                p = alt if alt.exists() else p
            if not p.exists():
                continue
            with p.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                for r in reader:
                    lab = (r.get("label") or "").strip()
                    if lab:
                        labels.append(lab)
        labels = list(dict.fromkeys(labels))
        if labels:
            return labels
    except Exception as e:
        logger.warning(f"load labels from csv failed: {e}")

    return list(dict.fromkeys(default_keywords))


@dataclass
class OllamaConfig:
    base_url: str
    chat_model: str
    embed_model: str
    timeout_s: float = 30.0


class OllamaClient:
    def __init__(self, cfg: Optional[OllamaConfig] = None):
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        chat_model = os.getenv("OLLAMA_CHAT_MODEL", "qwen3:8b")
        embed_model = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
        timeout_s = float(os.getenv("OLLAMA_TIMEOUT_S", "30"))

        self.cfg = cfg or OllamaConfig(
            base_url=base_url,
            chat_model=chat_model,
            embed_model=embed_model,
            timeout_s=timeout_s,
        )

    async def _post(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        url = self.cfg.base_url.rstrip("/") + path
        timeout = aiohttp.ClientTimeout(total=self.cfg.timeout_s)
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(url, json=payload) as resp:
                resp.raise_for_status()
                return await resp.json()

    async def embed_text(self, text: str) -> List[float]:
        text = (text or "").strip()
        if not text:
            return []
        data = await self._post("/api/embeddings", {"model": self.cfg.embed_model, "prompt": text})
        emb = data.get("embedding") or []
        return emb if isinstance(emb, list) else []

    async def generate(self, prompt: str) -> str:
        prompt = (prompt or "").strip()
        if not prompt:
            return ""
        data = await self._post("/api/generate", {"model": self.cfg.chat_model, "prompt": prompt, "stream": False})
        return (data.get("response") or "").strip()

    async def caption_image(self, prompt: str) -> str:
        """
        占位：如果你之后接入 VLM（例如 llava），这里统一出口。
        当前版本：直接用 generate(prompt)。
        """
        return await self.generate(prompt)

    async def extract_keywords(self, question: str) -> List[str]:
        """
        三级关键词提取：
        ① 词典命中（不调用LLM）
        ② LLM提取（带超时）
        ③ 正则兜底
        """
        question = (question or "").strip()
        if not question:
            return []

        ref_kws = load_reference_keywords()

        # ① 词典命中（保序去重）
        matched: List[str] = []
        for kw in ref_kws:
            if kw and kw in question and kw != "首都师范大学":
                matched.append(kw)
        matched = list(dict.fromkeys(matched))
        if matched:
            return matched[:5]

        # ② LLM
        try:
            kws = await asyncio.wait_for(self._llm_extract_keywords(question, ref_kws), timeout=8.0)
            if kws:
                return kws
        except asyncio.TimeoutError:
            logger.warning("LLM keyword extract timeout; fallback")
        except Exception as e:
            logger.warning(f"LLM keyword extract error; fallback: {e}")

        # ③ fallback
        return self._regex_fallback(question)

    async def _llm_extract_keywords(self, question: str, reference_keywords: List[str]) -> List[str]:
        prompt = f"""请从以下问题中提取最重要的关键词，用逗号分隔。
请优先选择与以下参考词相关的关键词：
参考词：{', '.join(reference_keywords[:200])}

注意：
- 只输出关键词本身，用逗号分隔
- 不要输出解释、编号、换行
- 如果不确定，可输出1-2个

问题：{question}

关键词："""
        resp = await self.generate(prompt)
        if not resp:
            return []
        clean = re.sub(r"^关键词：\s*", "", resp.strip(), flags=re.IGNORECASE)
        clean = re.sub(r"\s+", " ", clean)
        parts = re.split(r"[,，、\s]+", clean)
        kws = [p.strip() for p in parts if p.strip() and len(p.strip()) > 1]
        kws = list(dict.fromkeys(kws))
        kws = [kw for kw in kws if kw != "首都师范大学"]

        # 参考词相关度排序
        ref_set = {kw.lower() for kw in reference_keywords}
        def score(kw: str) -> int:
            k = kw.lower()
            if k in ref_set:
                return 2
            for r in ref_set:
                if r and (r in k or k in r):
                    return 1
            return 0
        kws = sorted(kws, key=score, reverse=True)
        return kws[:5]

    def _regex_fallback(self, question: str) -> List[str]:
        stop = {
            "哪里", "什么", "如何", "为什么", "请问", "可以",
            "怎么", "是否", "能否", "我", "你", "他", "的", "了",
            "在", "和", "有", "是", "这", "那", "此", "一下"
        }
        words: List[str] = []
        for w in re.findall(r"[\u4e00-\u9fa5a-zA-Z0-9]+", question):
            if len(w) > 1 and w not in stop and w != "首都师范大学":
                words.append(w)
        return list(dict.fromkeys(words))[:5]
