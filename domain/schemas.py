# domain/schemas.py
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Literal


class OutputMode(str, Enum):
    TEXT = "text"       # 仅文字
    IMAGE = "image"     # 仅图片
    BOTH = "both"       # 图文并茂


@dataclass
class QueryRequest:
    text: Optional[str] = None
    image_bytes: Optional[bytes] = None
    image_filename: Optional[str] = None
    output_mode: OutputMode = OutputMode.BOTH

    # 召回参数（可调）
    top_k_text: int = 5
    top_k_image: int = 5
    threshold_text: float = 0.35
    threshold_image: float = 0.30

    # 融合策略
    use_caption_fusion: bool = True
    caption_weight: float = 0.45      # 图片caption→文本检索的权重
    image_embed_weight: float = 0.55  # 图片embedding检索的权重


@dataclass
class EvidenceItem:
    node_id: str
    node_type: Literal["text", "image"]
    label: str
    score: float
    content: str
    uri: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrieveResult:
    text_evidence: List[EvidenceItem] = field(default_factory=list)
    image_evidence: List[EvidenceItem] = field(default_factory=list)
    debug: Dict[str, Any] = field(default_factory=dict)


@dataclass
class QueryResponse:
    output_mode: OutputMode
    text: Optional[str] = None
    images: List[EvidenceItem] = field(default_factory=list)  # image nodes
    evidence: RetrieveResult = field(default_factory=RetrieveResult)
    cache_hit: bool = False
