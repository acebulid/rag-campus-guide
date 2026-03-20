# （一）读取 campus_text.csv
# （二）读取 campus_image.csv
# （三）解析图片真实路径
# （四）生成 TextRecord 和 ImageRecord

# 它不做：

# （一）不连数据库
# （二）不创建表
# （三）不生成 embedding
# （四）不入库

# 它输出的是内存里的数据对象，不是数据库记录。



from typing import Dict, List, Any

from config.settings import settings
from domain.models import TextRecord, ImageRecord
from ingest.load_texts import load_texts
from ingest.load_images import load_images


def build_dataset() -> Dict[str, Any]:
    texts: List[TextRecord] = load_texts(settings.TEXT_CSV_PATH)
    images: List[ImageRecord] = load_images(settings.IMAGE_CSV_PATH, settings.IMAGE_DIR)

    return {
        "texts": texts,
        "images": images,
        "summary": {
            "text_count": len(texts),
            "image_count": len(images),
            "total_count": len(texts) + len(images),
        },
    }
