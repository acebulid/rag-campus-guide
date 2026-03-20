# 只负责命令行测试查询。

# 这是很有用的，因为你以后调试时不用每次都开前端。

# 验证 4 类检索：

# 一、文本查文本
# 二、文本查图片
# 三、图片查图片
# 四、图片查文本

import asyncio

from infra.db.postgres import init_pool, close_pool
from services.retrieval_service import RetrievalService


def print_results(title: str, rows):
    print(f"\n========== {title} ==========")
    if not rows:
        print("无结果")
        return

    for i, r in enumerate(rows, start=1):
        print(f"\n[{i}]")
        print("id:", r.id)
        print("type:", r.type)
        print("label:", r.label)
        print("score:", round(r.score, 4))
        print("uri:", r.uri)
        print("content:", r.content)
        print("metadata:", r.metadata)


async def main():
    await init_pool()
    service = RetrievalService()

    rows1 = await service.search_all_by_text("校门", top_k=5)
    print_results("文本查全库：校门", rows1)

    rows2 = await service.search_images_by_text("主楼", top_k=5)
    print_results("文本查图片：主楼", rows2)

    rows3 = await service.search_texts_by_text("校园交通便利", top_k=5)
    print_results("文本查文本：校园交通便利", rows3)

    rows4 = await service.search_images_by_image(
        image_path="./data/images/image-6.png",
        top_k=5,
    )
    print_results("图片查图片：./data/images/image-6.png", rows4)

    rows5 = await service.search_texts_by_image(
        image_path="./data/images/image-6.png",
        top_k=5,
    )
    print_results("图片查文本：./data/images/image-6.png", rows5)

    await close_pool()


if __name__ == "__main__":
    asyncio.run(main())
