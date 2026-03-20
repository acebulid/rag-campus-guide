# 另一个核心文件。

# 它只负责对 nodes 表做操作，比如：

# （一）create_table_if_not_exists  
# （二）upsert_node  
# （三）search_similar  
# （四）delete_all

# 它不负责图片读取，不负责 CSV 解析，不负责前端返回格式。

from __future__ import annotations

from typing import Any, Dict, List, Optional

import asyncpg

from config.settings import settings
from domain.models import Node, SearchResult
from infra.db.postgres import get_pool


class VectorStore:
    def __init__(self):
        self.embedding_dim = settings.EMBEDDING_DIM

    def _to_pgvector(self, embedding: List[float]) -> str:
        if not isinstance(embedding, list):
            raise TypeError(f"embedding 必须是 list[float]，实际是 {type(embedding)}")

        if len(embedding) != self.embedding_dim:
            raise ValueError(
                f"embedding 维度错误，期望 {self.embedding_dim}，实际 {len(embedding)}"
            )

        try:
            return "[" + ",".join(f"{float(x):.8f}" for x in embedding) + "]"
        except Exception as e:
            raise ValueError("embedding 无法转换为 pgvector 字符串") from e

    @staticmethod
    def _ensure_metadata_dict(metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        if metadata is None:
            return {}
        if not isinstance(metadata, dict):
            raise TypeError(f"metadata 必须是 dict，实际是 {type(metadata)}")
        return metadata

    @staticmethod
    def _row_to_node(row: asyncpg.Record) -> Node:
        metadata = row["metadata"] if isinstance(row["metadata"], dict) else {}
        return Node(
            id=str(row["id"]),
            type=str(row["type"]),
            label=str(row["label"]),
            content=row["content"],
            uri=row["uri"],
            metadata=metadata,
            embedding=None,
        )

    @staticmethod
    def _row_to_search_result(row: asyncpg.Record) -> SearchResult:
        metadata = row["metadata"] if isinstance(row["metadata"], dict) else {}
        return SearchResult(
            id=str(row["id"]),
            type=str(row["type"]),
            label=str(row["label"]),
            content=row["content"],
            uri=row["uri"],
            metadata=metadata,
            score=float(row["score"]) if row["score"] is not None else 0.0,
        )

    async def create_nodes_table(self) -> None:
        pool = await get_pool()

        create_extension_sql = """
        CREATE EXTENSION IF NOT EXISTS vector;
        """

        create_table_sql = f"""
        CREATE TABLE IF NOT EXISTS nodes (
            id TEXT PRIMARY KEY,
            type TEXT NOT NULL CHECK (type IN ('text', 'image')),
            label TEXT NOT NULL,
            content TEXT,
            uri TEXT,
            metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
            embedding vector({self.embedding_dim}),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        """

        create_type_index_sql = """
        CREATE INDEX IF NOT EXISTS idx_nodes_type ON nodes(type);
        """

        create_vector_index_sql = """
        CREATE INDEX IF NOT EXISTS idx_nodes_embedding_hnsw
        ON nodes USING hnsw (embedding vector_cosine_ops);
        """

        async with pool.acquire() as conn:
            await conn.execute(create_extension_sql)
            await conn.execute(create_table_sql)
            await conn.execute(create_type_index_sql)
            await conn.execute(create_vector_index_sql)

    async def clear_nodes(self) -> None:
        pool = await get_pool()
        async with pool.acquire() as conn:
            await conn.execute("TRUNCATE TABLE nodes;")

    async def count_nodes(self) -> int:
        pool = await get_pool()
        async with pool.acquire() as conn:
            value = await conn.fetchval("SELECT COUNT(*) FROM nodes;")
        return int(value)

    async def delete_node(self, node_id: str) -> None:
        pool = await get_pool()
        async with pool.acquire() as conn:
            await conn.execute("DELETE FROM nodes WHERE id = $1;", node_id)

    async def get_node_by_id(self, node_id: str) -> Optional[Node]:
        pool = await get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT id, type, label, content, uri, metadata, created_at
                FROM nodes
                WHERE id = $1
                LIMIT 1;
                """,
                node_id,
            )

        if row is None:
            return None

        return self._row_to_node(row)

    async def upsert_node(
        self,
        *,
        node_id: str,
        node_type: str,
        label: str,
        content: Optional[str],
        uri: Optional[str],
        metadata: Optional[Dict[str, Any]],
        embedding: List[float],
    ) -> None:
        if node_type not in ("text", "image"):
            raise ValueError("node_type 只能是 'text' 或 'image'")

        if not node_id:
            raise ValueError("node_id 不能为空")

        if not label:
            raise ValueError("label 不能为空")

        metadata = self._ensure_metadata_dict(metadata)
        embedding_str = self._to_pgvector(embedding)

        pool = await get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO nodes (
                    id, type, label, content, uri, metadata, embedding
                )
                VALUES (
                    $1, $2, $3, $4, $5, $6, $7::vector
                )
                ON CONFLICT (id) DO UPDATE SET
                    type = EXCLUDED.type,
                    label = EXCLUDED.label,
                    content = EXCLUDED.content,
                    uri = EXCLUDED.uri,
                    metadata = EXCLUDED.metadata,
                    embedding = EXCLUDED.embedding;
                """,
                node_id,
                node_type,
                label,
                content,
                uri,
                metadata,
                embedding_str,
            )

    async def batch_upsert_nodes(self, nodes: List[Node]) -> None:
        if not nodes:
            return

        pool = await get_pool()
        rows = []

        for node in nodes:
            if node.embedding is None:
                raise ValueError(f"节点 {node.id} 的 embedding 不能为空")

            metadata = self._ensure_metadata_dict(node.metadata)
            embedding_str = self._to_pgvector(node.embedding)

            rows.append(
                (
                    node.id,
                    node.type,
                    node.label,
                    node.content,
                    node.uri,
                    metadata,
                    embedding_str,
                )
            )

        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.executemany(
                    """
                    INSERT INTO nodes (
                        id, type, label, content, uri, metadata, embedding
                    )
                    VALUES (
                        $1, $2, $3, $4, $5, $6, $7::vector
                    )
                    ON CONFLICT (id) DO UPDATE SET
                        type = EXCLUDED.type,
                        label = EXCLUDED.label,
                        content = EXCLUDED.content,
                        uri = EXCLUDED.uri,
                        metadata = EXCLUDED.metadata,
                        embedding = EXCLUDED.embedding;
                    """,
                    rows,
                )

    async def search_similar(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        node_type: Optional[str] = None,
        score_threshold: Optional[float] = None,
    ) -> List[SearchResult]:
        if top_k <= 0:
            raise ValueError("top_k 必须大于 0")

        if node_type is not None and node_type not in ("text", "image"):
            raise ValueError("node_type 只能是 None、'text' 或 'image'")

        query_vector = self._to_pgvector(query_embedding)

        sql = """
        SELECT
            id,
            type,
            label,
            content,
            uri,
            metadata,
            1 - (embedding <=> $1::vector) AS score
        FROM nodes
        WHERE embedding IS NOT NULL
        """
        params: List[Any] = [query_vector]

        if node_type is not None:
            sql += f" AND type = ${len(params) + 1}"
            params.append(node_type)

        if score_threshold is not None:
            sql += f" AND (1 - (embedding <=> $1::vector)) >= ${len(params) + 1}"
            params.append(float(score_threshold))

        sql += """
        ORDER BY embedding <=> $1::vector
        """
        sql += f" LIMIT ${len(params) + 1}"
        params.append(top_k)

        pool = await get_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(sql, *params)

        return [self._row_to_search_result(row) for row in rows]

