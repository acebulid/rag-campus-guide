# infra/vision/clip_embedder.py
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor

logger = logging.getLogger(__name__)


@dataclass
class ClipConfig:
    model_name: str = "openai/clip-vit-base-patch32"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


class ClipEmbedder:
    """
    本地 CLIP 图片 embedding（用于“以图搜图”）。
    - 单例加载模型（线程安全）
    - 输入 bytes -> embedding(list[float])
    """
    _lock = threading.Lock()
    _model: Optional[AutoModel] = None
    _processor: Optional[AutoProcessor] = None
    _device: Optional[str] = None

    def __init__(self, cfg: Optional[ClipConfig] = None):
        self.cfg = cfg or ClipConfig()
        self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        with self._lock:
            if self.__class__._model is not None:
                return
            logger.info(f"Loading CLIP model: {self.cfg.model_name} on {self.cfg.device}")
            model = AutoModel.from_pretrained(self.cfg.model_name)
            processor = AutoProcessor.from_pretrained(self.cfg.model_name)
            model.to(self.cfg.device)
            model.eval()
            self.__class__._model = model
            self.__class__._processor = processor
            self.__class__._device = self.cfg.device

    def embed_image_bytes(self, image_bytes: bytes) -> List[float]:
        if not image_bytes:
            return []
        self._ensure_loaded()
        assert self.__class__._model is not None
        assert self.__class__._processor is not None

        img = Image.open(io_bytes(image_bytes)).convert("RGB")
        inputs = self.__class__._processor(
            images=img,
            return_tensors="pt",
            input_data_format="channels_last"
        )
        inputs = {k: v.to(self.__class__._device) for k, v in inputs.items()}

        with torch.no_grad():
            feats = self.__class__._model.get_image_features(**inputs)
            feats = feats / feats.norm(dim=-1, keepdim=True)

        emb = feats.squeeze(0).detach().cpu().numpy().astype(np.float32).tolist()
        return emb


def io_bytes(b: bytes):
    import io
    return io.BytesIO(b)
