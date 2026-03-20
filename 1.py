from ingest.build_dataset import build_dataset

data = build_dataset()

print("数据集汇总：", data["summary"])

print("\n前2条文本：")
for item in data["texts"][:2]:
    print(item)

print("\n前2条图片：")
for item in data["images"][:2]:
    print(item)