# 只负责批量导入数据。

# 流程应该是：

# 读取数据  
# 调用 embedder  
# 调用 vector_store.upsert_node  
# 完成索引构建

# （一）连数据库
# （二）确保表存在
# （三）调用 build_dataset() 取到文本和图片
# （四）调用 ClipEmbedder 生成 embedding
# （五）调用 VectorStore 把节点写入 nodes 表


# init_db.py 是负责初始化数据库的，建表和建索引，但不导入数据，确保数据库环境 OK
# build_dataset.py 的测试脚本，确保原始数据能读出来
# build_index.py 把数据真正编码并入库

import asyncio
from typing import List

from domain.models import Node
from infra.db.postgres import init_pool, close_pool
from infra.db.vector_store import VectorStore
from infra.vision.clip_embedder import ClipEmbedder
from ingest.build_dataset import build_dataset


async def main():
    print("========== 开始构建索引 ==========")

    # 一、初始化
    await init_pool()
    store = VectorStore()
    embedder = ClipEmbedder()

    await store.create_nodes_table()

    # 二、读取数据
    data = build_dataset()
    texts = data["texts"]
    images = data["images"]

    print(f"\n读取数据完成：文本 {len(texts)} 条，图片 {len(images)} 条")

    nodes: List[Node] = []

    # =========================
    # 三、文本编码
    # =========================
    print("\n========== 开始编码文本 ==========")

    for i, item in enumerate(texts, start=1):
        emb = embedder.embed_text(item.content)

        # ===== DEBUG 1：检查 embedding =====
        if i <= 2:
            print(f"\n[DEBUG 文本 {i}]")
            print("id:", item.id)
            print("label:", item.label)
            print("embedding 类型:", type(emb))
            print("embedding 长度:", len(emb))
            print("前5维:", emb[:5])
            print("元素类型:", type(emb[0]))

        # ===== 强校验 =====
        if not isinstance(emb, list):
            raise TypeError(f"文本 embedding 不是 list，而是 {type(emb)}")

        if len(emb) != 512:
            raise ValueError(f"文本 embedding 维度错误: {len(emb)}")

        node = Node(
            id=f"text-{item.id}",
            type="text",
            label=item.label,
            content=item.content,
            uri=None,
            metadata=item.metadata,
            embedding=emb,
        )

        nodes.append(node)

        if i % 5 == 0 or i == len(texts):
            print(f"文本已编码 {i}/{len(texts)}")

    # =========================
    # 四、图片编码
    # =========================
    print("\n========== 开始编码图片 ==========")

    for i, item in enumerate(images, start=1):
        emb = embedder.embed_image_path(item.uri)

        # ===== DEBUG 2：检查 embedding =====
        if i <= 2:
            print(f"\n[DEBUG 图片 {i}]")
            print("id:", item.id)
            print("label:", item.label)
            print("uri:", item.uri)
            print("embedding 类型:", type(emb))
            print("embedding 长度:", len(emb))
            print("前5维:", emb[:5])
            print("元素类型:", type(emb[0]))

        # ===== 强校验 =====
        if not isinstance(emb, list):
            raise TypeError(f"图片 embedding 不是 list，而是 {type(emb)}")

        if len(emb) != 512:
            raise ValueError(f"图片 embedding 维度错误: {len(emb)}")

        node = Node(
            id=f"image-{item.id}",
            type="image",
            label=item.label,
            content=item.content,
            uri=item.uri,
            metadata=item.metadata,
            embedding=emb,
        )

        nodes.append(node)

        if i % 10 == 0 or i == len(images):
            print(f"图片已编码 {i}/{len(images)}")

    # =========================
    # 五、入库前总检查
    # =========================
    print("\n========== 入库前检查 ==========")
    print("总节点数:", len(nodes))

    # 随机抽2个看看结构
    for i in range(min(2, len(nodes))):
        n = nodes[i]
        print(f"\n[DEBUG Node {i}]")
        print("id:", n.id)
        print("type:", n.type)
        print("label:", n.label)
        print("embedding 长度:", len(n.embedding))

    # =========================
    # 六、入库
    # =========================
    print("\n========== 开始写入数据库 ==========")

    await store.clear_nodes()
    await store.batch_upsert_nodes(nodes)

    total = await store.count_nodes()
    print(f"\n索引构建完成，数据库节点数: {total}")

    await close_pool()
    print("数据库连接已关闭")


if __name__ == "__main__":
    asyncio.run(main())


