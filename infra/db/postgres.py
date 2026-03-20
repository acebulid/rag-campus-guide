# 只做连接池初始化。
# 职责是：

# （一）创建 asyncpg pool  
# （二）注册 json/jsonb codec  
# （三）提供 get_pool()

# 不要把 SQL 业务全堆这里。
# 关键点：连接池 + JSONB codec


import asyncpg
import json
from typing import Optional

from config.settings import settings


_pool: Optional[asyncpg.Pool] = None


async def init_pool():
    global _pool

    if _pool is not None:
        return _pool

    async def _init_conn(conn: asyncpg.Connection):
        # 关键：正确注册 JSON / JSONB codec
        await conn.set_type_codec(
            "json",
            encoder=json.dumps,
            decoder=json.loads,
            schema="pg_catalog"
        )
        await conn.set_type_codec(
            "jsonb",
            encoder=json.dumps,
            decoder=json.loads,
            schema="pg_catalog"
        )

    _pool = await asyncpg.create_pool(
        dsn=settings.DATABASE_URL,
        min_size=1,
        max_size=5,
        init=_init_conn
    )

    return _pool


async def get_pool() -> asyncpg.Pool:
    if _pool is None:
        raise RuntimeError("数据库连接池未初始化，请先调用 init_pool()")
    return _pool


async def close_pool():
    global _pool
    if _pool:
        await _pool.close()
        _pool = None
