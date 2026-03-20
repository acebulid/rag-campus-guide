# 只放数据模型,定义“系统里的数据长什么样”
# （一）Node  
# （二）SearchResult  
# （三）TextRecord  
# （四）ImageRecord
# 不要在这里写数据库逻辑，不要写业务逻辑。

from dataclasses import dataclass
from typing import Optional, Dict, Any, List


# ---------- 原始数据 ----------

@dataclass
class TextRecord:
    id: str
    label: str
    content: str
    metadata: Dict[str, Any]


@dataclass
class ImageRecord:
    id: str
    label: str
    uri: str
    content: Optional[str]
    metadata: Dict[str, Any]


# ---------- 数据库节点 ----------

@dataclass
class Node:
    id: str
    type: str  # text / image
    label: str
    content: Optional[str]
    uri: Optional[str]
    metadata: Dict[str, Any]
    embedding: Optional[List[float]] = None


# ---------- 检索结果 ----------

@dataclass
class SearchResult:
    id: str
    type: str
    label: str
    content: Optional[str]
    uri: Optional[str]
    metadata: Dict[str, Any]
    score: float
