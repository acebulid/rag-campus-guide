# function/database_function.py
# 兼容层：让旧代码仍可 `from function.database_function import PostgreSQLVectorStore`
# 新结构中我们用 infra/db/vector_store.py 的 VectorStore

from infra.db.vector_store import VectorStore as PostgreSQLVectorStore  # noqa: F401
