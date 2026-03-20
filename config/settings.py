# 统一管理配置
# （一）数据库 DSN  
# （二）CLIP 模型名  
# （三）图片目录路径  
# （四）CSV 路径  
# （五）默认 top_k  
# （六）设备 cpu/cuda

from dataclasses import dataclass
import os


@dataclass
class Settings:
    # 基本信息
    APP_NAME: str = "Campus RAG"
    DEBUG: bool = True

    # 数据库
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL",
        "postgresql://postgres:postgres@localhost:5432/campus_rag"
    )

    # CLIP 模型
    CLIP_MODEL_NAME: str = os.getenv(
        "CLIP_MODEL_NAME",
        "openai/clip-vit-base-patch32"
    )

    DEVICE: str = os.getenv("DEVICE", "auto")  # "cpu", "cuda", or "auto"

    # 数据路径
    DATA_ROOT: str = os.getenv("DATA_ROOT", "./data")
    TEXT_CSV_PATH: str = os.getenv("TEXT_CSV_PATH", "./data/texts.csv")
    IMAGE_CSV_PATH: str = os.getenv("IMAGE_CSV_PATH", "./data/images.csv")
    IMAGE_DIR: str = os.getenv("IMAGE_DIR", "./data/images")

    # 检索参数
    DEFAULT_TOP_K: int = int(os.getenv("DEFAULT_TOP_K", "5"))

    # 向量维度（CLIP 投影空间）
    EMBEDDING_DIM: int = int(os.getenv("EMBEDDING_DIM", "512"))

    STREAMLIT_PAGE_TITLE: str = os.getenv("STREAMLIT_PAGE_TITLE", "Campus RAG")

# 单例配置
settings = Settings()
