# utils/format_utils.py
from __future__ import annotations

from typing import Any, Dict, List, Optional


def safe_preview(text: Optional[str], max_len: int = 200) -> str:
    if not text:
        return ""
    s = str(text).replace("\n", " ").strip()
    return s if len(s) <= max_len else s[:max_len] + "..."


def build_llm_context(text_evidence: List[Dict[str, Any]], image_evidence: List[Dict[str, Any]]) -> str:
    """
    把“文本证据 + 图片证据”拼成 LLM 可用的上下文。
    UI 未来能展示图片时，image_evidence 的 uri 可直接用于展示；
    现在也可以作为“证据引用”。
    """
    parts: List[str] = []

    if text_evidence:
        parts.append("【文本证据】")
        for i, e in enumerate(text_evidence, 1):
            parts.append(f"{i}. 地点：{e.get('label','')} | 相似度：{e.get('score',0):.3f}")
            parts.append(safe_preview(e.get("content", ""), 500))

    if image_evidence:
        parts.append("\n【图片证据】")
        for i, e in enumerate(image_evidence, 1):
            parts.append(f"{i}. 地点：{e.get('label','')} | 相似度：{e.get('score',0):.3f}")
            parts.append(f"图片路径：{e.get('uri','')}")
            parts.append("图片描述：")
            parts.append(safe_preview(e.get("content", ""), 300))

    return "\n".join(parts).strip()
