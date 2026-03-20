from __future__ import annotations

import io
import threading
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from transformers import CLIPModel, CLIPProcessor

from config.settings import settings


@dataclass
class ClipRuntimeConfig:
    model_name: str = settings.CLIP_MODEL_NAME
    device: str = settings.DEVICE


class ClipEmbedder:
    _lock = threading.Lock()
    _model: Optional[CLIPModel] = None
    _processor: Optional[CLIPProcessor] = None
    _device: Optional[str] = None
    _model_name: Optional[str] = None

    def __init__(self, cfg: Optional[ClipRuntimeConfig] = None):
        self.cfg = cfg or ClipRuntimeConfig()
        self._ensure_loaded()

    def _ensure_loaded(self) -> None:
        with self._lock:
            if (
                self.__class__._model is not None
                and self.__class__._processor is not None
                and self.__class__._device is not None
                and self.__class__._model_name == self.cfg.model_name
            ):
                return

            device = self.cfg.device
            if device == "auto":
                device = "cuda" if torch.cuda.is_available() else "cpu"
            elif device == "cuda" and not torch.cuda.is_available():
                device = "cpu"

            model = CLIPModel.from_pretrained(self.cfg.model_name)
            processor = CLIPProcessor.from_pretrained(self.cfg.model_name)

            model.to(device)
            model.eval()

            self.__class__._model = model
            self.__class__._processor = processor
            self.__class__._device = device
            self.__class__._model_name = self.cfg.model_name

    @staticmethod
    def _normalize(feats: torch.Tensor) -> torch.Tensor:
        return feats / feats.norm(dim=-1, keepdim=True)

    @staticmethod
    def _extract_feature_tensor(outputs) -> torch.Tensor:
        if isinstance(outputs, torch.Tensor):
            return outputs

        if hasattr(outputs, "pooler_output") and isinstance(outputs.pooler_output, torch.Tensor):
            return outputs.pooler_output

        if hasattr(outputs, "text_embeds") and isinstance(outputs.text_embeds, torch.Tensor):
            return outputs.text_embeds

        if hasattr(outputs, "image_embeds") and isinstance(outputs.image_embeds, torch.Tensor):
            return outputs.image_embeds

        raise TypeError(f"无法从模型输出中提取 Tensor，实际类型是 {type(outputs)}")

    def embed_text(self, text: str) -> List[float]:
        if not isinstance(text, str):
            raise TypeError("text 必须是字符串")
        if not text.strip():
            raise ValueError("text 不能为空")

        self._ensure_loaded()
        model = self.__class__._model
        processor = self.__class__._processor
        device = self.__class__._device

        assert model is not None
        assert processor is not None
        assert device is not None

        inputs = processor(
            text=[text],
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(device)

        with torch.no_grad():
            outputs = model.get_text_features(**inputs)
            feats = self._extract_feature_tensor(outputs)
            feats = self._normalize(feats)

        emb = feats.squeeze(0).detach().cpu().numpy().astype(np.float32).tolist()

        if len(emb) != settings.EMBEDDING_DIM:
            raise ValueError(
                f"文本向量维度错误，期望 {settings.EMBEDDING_DIM}，实际 {len(emb)}"
            )

        return emb

    def embed_image_bytes(self, image_bytes: bytes) -> List[float]:
        if not image_bytes:
            raise ValueError("image_bytes 不能为空")

        self._ensure_loaded()
        model = self.__class__._model
        processor = self.__class__._processor
        device = self.__class__._device

        assert model is not None
        assert processor is not None
        assert device is not None

        try:
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except UnidentifiedImageError as e:
            raise ValueError("无法识别图片内容") from e

        inputs = processor(
            images=image,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            outputs = model.get_image_features(**inputs)
            feats = self._extract_feature_tensor(outputs)
            feats = self._normalize(feats)

        emb = feats.squeeze(0).detach().cpu().numpy().astype(np.float32).tolist()

        if len(emb) != settings.EMBEDDING_DIM:
            raise ValueError(
                f"图片向量维度错误，期望 {settings.EMBEDDING_DIM}，实际 {len(emb)}"
            )

        return emb

    def embed_image_path(self, image_path: str) -> List[float]:
        if not image_path:
            raise ValueError("image_path 不能为空")

        with open(image_path, "rb") as f:
            image_bytes = f.read()

        return self.embed_image_bytes(image_bytes)

    @property
    def device(self) -> str:
        self._ensure_loaded()
        assert self.__class__._device is not None
        return self.__class__._device

    @property
    def model_name(self) -> str:
        self._ensure_loaded()
        assert self.__class__._model_name is not None
        return self.__class__._model_name
