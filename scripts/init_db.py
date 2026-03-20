# （一）连数据库
# （二）创建 nodes 表
# （三）创建索引
# （四）确认数据库准备好了

# （一）不读 CSV
# （二）不编码文本或图片
# （三）不写入具体业务数据
# （四）不做检索测试

# 所以它跑完以后，数据库里可以还是 0 条数据，这很正常

import asyncio

from infra.db.postgres import init_pool, close_pool
from infra.db.vector_store import VectorStore


async def main():
    print("开始初始化数据库...")

    await init_pool()
    store = VectorStore()

    await store.create_nodes_table()

    total = await store.count_nodes()
    print(f"数据库初始化完成，当前 nodes 表记录数：{total}")

    await close_pool()
    print("数据库连接已关闭")


if __name__ == "__main__":
    asyncio.run(main())
