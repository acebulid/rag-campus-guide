# infra/db/vector_store.py
from __future__ import annotations

import asyncpg
import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Literal

logger = logging.getLogger(__name__)


@dataclass
class NodeRow:
    id: str
    type: Literal["text", "image"]
    label: str
    content: str
    uri: Optional[str]
    metadata: Dict[str, Any]
    score: float

def _to_vector_str(vec: List[float]) -> str:
    # pgvector 接受格式："[0.1,0.2,...]"
    # 用 repr/format 都行，这里用高精度但不过分膨胀
    return "[" + ",".join(f"{float(x):.8f}" for x in vec) + "]"

class VectorStore:
    """
    nodes + edges 两表：
      - nodes: 统一承载 text/image 节点
      - edges: 显式文本-图像关联边（text-image）

    维度自动探测：
      - create_tables() 需要先知道 text_dim / image_dim
      - 由脚本层先调用 detect_dims(text_dim, image_dim) 再 create_tables()
    """

    def __init__(self, dsn: Optional[str] = None):
        self.dsn = dsn or self._get_dsn()
        self.pool: Optional[asyncpg.Pool] = None

        self.text_dim: Optional[int] = None
        self.image_dim: Optional[int] = None

        self.index_type = os.getenv("VECTOR_INDEX_TYPE", "hnsw").lower()  # hnsw/ivfflat

    def _get_dsn(self) -> str:
        host = os.getenv("DB_HOST", "localhost")
        port = os.getenv("DB_PORT", "5432")
        user = os.getenv("DB_USER", "postgres")
        pwd = os.getenv("DB_PASSWORD", "postgres")
        name = os.getenv("DB_NAME", "campus_guide")
        return f"postgresql://{user}:{pwd}@{host}:{port}/{name}"

    async def connect(self, min_size: int = 2, max_size: int = 10) -> None:
        if self.pool:
            return
        self.pool = await asyncpg.create_pool(
            dsn=self.dsn,
            min_size=int(os.getenv("DB_POOL_MIN", str(min_size))),
            max_size=int(os.getenv("DB_POOL_MAX", str(max_size))),
            command_timeout=float(os.getenv("DB_COMMAND_TIMEOUT_S", "60")),
        )

    async def close(self) -> None:
        if self.pool:
            await self.pool.close()
        self.pool = None

    def detect_dims(self, text_dim: int, image_dim: int) -> None:
        if not isinstance(text_dim, int) or text_dim <= 0:
            raise ValueError(f"invalid text_dim: {text_dim}")
        if not isinstance(image_dim, int) or image_dim <= 0:
            raise ValueError(f"invalid image_dim: {image_dim}")
        self.text_dim = text_dim
        self.image_dim = image_dim

    async def create_tables(self, drop_existing: bool = True) -> None:
        if not self.pool:
            raise RuntimeError("VectorStore not connected")
        if not self.text_dim or not self.image_dim:
            raise RuntimeError("dims not detected; call detect_dims(text_dim, image_dim) before create_tables()")

        async with self.pool.acquire() as conn:
            await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            await conn.execute("CREATE EXTENSION IF NOT EXISTS pgcrypto")

            if drop_existing:
                await conn.execute("DROP TABLE IF EXISTS edges CASCADE")
                await conn.execute("DROP TABLE IF EXISTS nodes CASCADE")

            await conn.execute(f"""
                CREATE TABLE IF NOT EXISTS nodes (
                    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
                    type TEXT NOT NULL CHECK (type IN ('text','image')),
                    label TEXT NOT NULL,
                    content TEXT NOT NULL,
                    uri TEXT,
                    metadata JSONB NOT NULL DEFAULT '{{}}',
                    embedding_text vector({self.text_dim}),
                    embedding_image vector({self.image_dim}),
                    created_at TIMESTAMPTZ DEFAULT NOW()
                );
            """)

            await conn.execute("""
                CREATE TABLE IF NOT EXISTS edges (
                    src_id UUID NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
                    dst_id UUID NOT NULL REFERENCES nodes(id) ON DELETE CASCADE,
                    edge_type TEXT NOT NULL DEFAULT 'text-image',
                    score FLOAT NOT NULL DEFAULT 0,
                    created_at TIMESTAMPTZ DEFAULT NOW(),
                    PRIMARY KEY (src_id, dst_id, edge_type)
                );
            """)

            # 索引：向量索引 + 常规索引
            if self.index_type == "ivfflat":
                await conn.execute("""
                    CREATE INDEX IF NOT EXISTS nodes_embedding_text_idx
                    ON nodes USING ivfflat (embedding_text vector_cosine_ops)
                    WITH (lists = 100);
                """)
                await conn.execute("""
                    CREATE INDEX IF NOT EXISTS nodes_embedding_image_idx
                    ON nodes USING ivfflat (embedding_image vector_cosine_ops)
                    WITH (lists = 100);
                """)
            else:
                await conn.execute("""
                    CREATE INDEX IF NOT EXISTS nodes_embedding_text_idx
                    ON nodes USING hnsw (embedding_text vector_cosine_ops)
                    WITH (m = 16, ef_construction = 64);
                """)
                await conn.execute("""
                    CREATE INDEX IF NOT EXISTS nodes_embedding_image_idx
                    ON nodes USING hnsw (embedding_image vector_cosine_ops)
                    WITH (m = 16, ef_construction = 64);
                """)

            await conn.execute("CREATE INDEX IF NOT EXISTS nodes_type_idx ON nodes(type)")
            await conn.execute("CREATE INDEX IF NOT EXISTS nodes_label_idx ON nodes(label)")
            await conn.execute("CREATE INDEX IF NOT EXISTS edges_dst_idx ON edges(dst_id)")
            await conn.execute("CREATE INDEX IF NOT EXISTS edges_src_idx ON edges(src_id)")

            logger.info(f"tables ready (text_dim={self.text_dim}, image_dim={self.image_dim}, index={self.index_type})")

    async def insert_text_node(self, label: str, content: str, embedding_text: List[float], metadata: Optional[Dict[str, Any]] = None) -> str:
        if not self.pool:
            raise RuntimeError("VectorStore not connected")
        if not embedding_text:
            raise ValueError("empty embedding_text")
        metadata = metadata or {}
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO nodes(type,label,content,metadata,embedding_text)
                VALUES('text',$1,$2,$3,$4::vector)
                RETURNING id
                """,
                label, content, json.dumps(metadata), _to_vector_str(embedding_text)
            )
            return str(row["id"])

    async def insert_image_node(self, label: str, uri: str, caption: str, embedding_image: List[float], metadata: Optional[Dict[str, Any]] = None) -> str:
        if not self.pool:
            raise RuntimeError("VectorStore not connected")
        if not embedding_image:
            raise ValueError("empty embedding_image")
        metadata = metadata or {}
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO nodes(type,label,content,uri,metadata,embedding_image)
                VALUES('image',$1,$2,$3,$4,$5::vector)
                RETURNING id
                """,
                label, caption, uri, json.dumps(metadata), _to_vector_str(embedding_image)
            )
            return str(row["id"])

    async def upsert_edge(self, src_id: str, dst_id: str, edge_type: str = "text-image", score: float = 0.0) -> None:
        if not self.pool:
            raise RuntimeError("VectorStore not connected")
        async with self.pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO edges(src_id,dst_id,edge_type,score)
                VALUES($1,$2,$3,$4)
                ON CONFLICT (src_id,dst_id,edge_type)
                DO UPDATE SET score = EXCLUDED.score
                """,
                src_id, dst_id, edge_type, score
            )

    async def search_text(self, query_embedding: List[float], top_k: int, threshold: float, type_filter: Optional[str] = "text") -> List[NodeRow]:
        if not self.pool:
            raise RuntimeError("VectorStore not connected")
        if not query_embedding:
            return []
        where = "embedding_text IS NOT NULL"
        if type_filter:
            where += " AND type = $4"
        sql = f"""
            SELECT id, type, label, content, uri, metadata,
                   1 - (embedding_text <=> $1::vector) AS score
            FROM nodes
            WHERE {where}
              AND (1 - (embedding_text <=> $1::vector)) >= $3
            ORDER BY embedding_text <=> $1::vector
            LIMIT $2
        """
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(sql, _to_vector_str(query_embedding), top_k, threshold, type_filter)
        return [NodeRow(
            id=str(r["id"]),
            type=r["type"],
            label=r["label"],
            content=r["content"],
            uri=r["uri"],
            metadata=dict(r["metadata"] or {}),
            score=float(r["score"] or 0.0)
        ) for r in rows]

    async def search_image(self, query_embedding: List[float], top_k: int, threshold: float, type_filter: Optional[str] = "image") -> List[NodeRow]:
        if not self.pool:
            raise RuntimeError("VectorStore not connected")
        if not query_embedding:
            return []
        where = "embedding_image IS NOT NULL"
        if type_filter:
            where += " AND type = $4"
        sql = f"""
            SELECT id, type, label, content, uri, metadata,
                   1 - (embedding_image <=> $1::vector) AS score
            FROM nodes
            WHERE {where}
              AND (1 - (embedding_image <=> $1::vector)) >= $3
            ORDER BY embedding_image <=> $1::vector
            LIMIT $2
        """
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(sql, _to_vector_str(query_embedding), top_k, threshold, type_filter)
        return [NodeRow(
            id=str(r["id"]),
            type=r["type"],
            label=r["label"],
            content=r["content"],
            uri=r["uri"],
            metadata=dict(r["metadata"] or {}),
            score=float(r["score"] or 0.0)
        ) for r in rows]

    async def expand_to_images(self, text_node_ids: List[str], top_k_per_text: int = 2) -> List[NodeRow]:
        if not self.pool or not text_node_ids:
            return []
        limit = max(1, top_k_per_text * len(text_node_ids))
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT n.id, n.type, n.label, n.content, n.uri, n.metadata, e.score
                FROM edges e
                JOIN nodes n ON n.id = e.dst_id
                WHERE e.src_id = ANY($1::uuid[])
                  AND n.type = 'image'
                  AND e.edge_type = 'text-image'
                ORDER BY e.score DESC
                LIMIT $2
                """,
                text_node_ids, limit
            )
        return [NodeRow(
            id=str(r["id"]),
            type=r["type"],
            label=r["label"],
            content=r["content"],
            uri=r["uri"],
            metadata=dict(r["metadata"] or {}),
            score=float(r["score"] or 0.0)
        ) for r in rows]

    async def expand_to_texts(self, image_node_ids: List[str], top_k_per_image: int = 2) -> List[NodeRow]:
        if not self.pool or not image_node_ids:
            return []
        limit = max(1, top_k_per_image * len(image_node_ids))
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT n.id, n.type, n.label, n.content, n.uri, n.metadata, e.score
                FROM edges e
                JOIN nodes n ON n.id = e.src_id
                WHERE e.dst_id = ANY($1::uuid[])
                  AND n.type = 'text'
                  AND e.edge_type = 'text-image'
                ORDER BY e.score DESC
                LIMIT $2
                """,
                image_node_ids, limit
            )
        return [NodeRow(
            id=str(r["id"]),
            type=r["type"],
            label=r["label"],
            content=r["content"],
            uri=r["uri"],
            metadata=dict(r["metadata"] or {}),
            score=float(r["score"] or 0.0)
        ) for r in rows]
