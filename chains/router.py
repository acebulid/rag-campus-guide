# chains/router.py
from __future__ import annotations

from typing import Optional

from chains.chain_a_image import ChainAImage
from chains.chain_b_text import ChainBText
from chains.chain_c_retrieve import ChainCRetrieve
from domain.schemas import QueryRequest, RetrieveResult, EvidenceItem


class ChainRouter:
    """
    入口路由：
      - text / image / multimodal
      - 统一输出 evidence
    """
    def __init__(self, chain_a: ChainAImage, chain_b: ChainBText, chain_c: ChainCRetrieve):
        self.chain_a = chain_a
        self.chain_b = chain_b
        self.chain_c = chain_c

    async def retrieve(self, req: QueryRequest) -> RetrieveResult:
        result = RetrieveResult(debug={})
        has_text = bool((req.text or "").strip())
        has_image = req.image_bytes is not None and len(req.image_bytes) > 0

        # 1) text branch
        text_nodes = []
        if has_text:
            text_embs = await self.chain_b.build_query_embeddings(req.text or "")
            text_nodes = await self.chain_c.retrieve_from_text_embeddings(
                text_embeddings=text_embs,
                top_k=req.top_k_text,
                threshold=req.threshold_text
            )
            result.debug["text_hits"] = len(text_nodes)

        # 2) image branch
        image_nodes = []
        caption_text_nodes = []
        if has_image:
            feats = await self.chain_a.extract_features(req.image_bytes, use_caption=req.use_caption_fusion)
            image_nodes = await self.chain_c.retrieve_from_image_embedding(
                image_embedding=feats.image_embedding,
                top_k=req.top_k_image,
                threshold=req.threshold_image
            )
            result.debug["image_hits"] = len(image_nodes)

            # caption→text 检索（融合用）
            if req.use_caption_fusion and feats.caption_embedding:
                caption_text_nodes = await self.chain_c.retrieve_from_text_embeddings(
                    text_embeddings=[feats.caption_embedding],
                    top_k=req.top_k_text,
                    threshold=req.threshold_text
                )
                result.debug["caption_text_hits"] = len(caption_text_nodes)

        # 3) expand edges (text->images / image->texts)
        expanded_images = []
        if text_nodes:
            expanded_images = await self.chain_c.expand_images_from_texts(text_nodes, top_k_per_text=2)

        expanded_texts = []
        if image_nodes:
            expanded_texts = await self.chain_c.expand_texts_from_images(image_nodes, top_k_per_image=2)

        # 4) fusion & build evidence lists
        # 文本证据 = 直接 text 检索 +（如果图片输入）由图片扩展出来的文本 + caption 文本检索
        merged_text = fuse_text_nodes(text_nodes, expanded_texts, caption_text_nodes,
                                     w_main=1.0, w_from_img=0.85, w_caption=req.caption_weight)

        # 图片证据 = 直接 image 检索 + text 扩展图片（若有）
        merged_img = fuse_image_nodes(image_nodes, expanded_images,
                                     w_main=req.image_embed_weight, w_from_text=0.90)

        result.text_evidence = [to_evidence(n) for n in merged_text[:req.top_k_text]]
        result.image_evidence = [to_evidence(n) for n in merged_img[:req.top_k_image]]
        return result


def to_evidence(n) -> EvidenceItem:
    return EvidenceItem(
        node_id=n.id,
        node_type=n.type,
        label=n.label,
        score=float(n.score),
        content=n.content,
        uri=n.uri,
        metadata=n.metadata or {}
    )


def fuse_text_nodes(a, b, c, w_main: float, w_from_img: float, w_caption: float):
    scored = {}
    for n in a:
        scored[n.id] = (n, n.score * w_main)
    for n in b:
        cur = scored.get(n.id)
        s = n.score * w_from_img
        scored[n.id] = (n, (cur[1] + s) if cur else s)
    for n in c:
        cur = scored.get(n.id)
        s = n.score * w_caption
        scored[n.id] = (n, (cur[1] + s) if cur else s)
    out = [(v[0], v[1]) for v in scored.values()]
    out.sort(key=lambda x: x[1], reverse=True)
    # 写回融合后的 score（用于排序显示）
    for n, s in out:
        n.score = s
    return [n for n, _ in out]


def fuse_image_nodes(a, b, w_main: float, w_from_text: float):
    scored = {}
    for n in a:
        scored[n.id] = (n, n.score * w_main)
    for n in b:
        cur = scored.get(n.id)
        s = n.score * w_from_text
        scored[n.id] = (n, (cur[1] + s) if cur else s)
    out = [(v[0], v[1]) for v in scored.values()]
    out.sort(key=lambda x: x[1], reverse=True)
    for n, s in out:
        n.score = s
    return [n for n, _ in out]
