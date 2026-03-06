# app/streamlit_app.py
import asyncio
import logging
import os
from pathlib import Path

import streamlit as st

from chains.chain_a_image import ChainAImage
from chains.chain_b_text import ChainBText
from chains.chain_c_retrieve import ChainCRetrieve
from chains.router import ChainRouter
from domain.schemas import OutputMode, QueryRequest
from infra.db.vector_store import VectorStore
from infra.llm.ollama_client import OllamaClient
from infra.vision.clip_embedder import ClipEmbedder
from services.query_service import QueryService

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

st.set_page_config(page_title="校园导览多模态RAG", layout="wide")
st.title("校园导览：多模态检索增强（文字/图片提问 & 三种输出模式）")

# ---- 初始化依赖（全局单例）----
@st.cache_resource
def build_app():
    llm = OllamaClient()
    clip = ClipEmbedder()
    store = VectorStore()

    async def _init():
        await store.connect()
    asyncio.run(_init())

    chain_a = ChainAImage(clip=clip, llm=llm)
    chain_b = ChainBText(llm=llm)
    chain_c = ChainCRetrieve(store=store)
    router = ChainRouter(chain_a=chain_a, chain_b=chain_b, chain_c=chain_c)

    service = QueryService(router=router, llm=llm)
    return service

service = build_app()

# ---- UI 控件 ----
col1, col2 = st.columns([2, 1])

with col1:
    q_text = st.text_area("文字提问（可空）", height=120, placeholder="例如：图书馆怎么走？/ 这是哪里？")
    uploaded = st.file_uploader("图片提问（可空）", type=["png", "jpg", "jpeg"])

with col2:
    mode = st.radio(
        "输出模式",
        options=[OutputMode.TEXT.value, OutputMode.IMAGE.value, OutputMode.BOTH.value],
        index=2,
        horizontal=False
    )
    use_caption = st.checkbox("启用图片caption融合（推荐）", value=True)
    top_k_text = st.slider("TopK-文本", 1, 10, 5)
    top_k_img = st.slider("TopK-图片", 1, 10, 5)

run = st.button("开始回答")

if run:
    image_bytes = uploaded.read() if uploaded else None
    req = QueryRequest(
        text=q_text,
        image_bytes=image_bytes,
        image_filename=(uploaded.name if uploaded else None),
        output_mode=OutputMode(mode),
        top_k_text=top_k_text,
        top_k_image=top_k_img,
        use_caption_fusion=use_caption,
    )

    with st.spinner("检索与生成中..."):
        resp = asyncio.run(service.answer(req))

    if resp.cache_hit:
        st.info("✅ 命中缓存（暂存历史）")

    if resp.output_mode in (OutputMode.TEXT, OutputMode.BOTH) and resp.text:
        st.subheader("回答（文字）")
        st.write(resp.text)

    if resp.output_mode in (OutputMode.IMAGE, OutputMode.BOTH) and resp.images:
        st.subheader("回答（图片证据）")
        for i, img in enumerate(resp.images, 1):
            st.markdown(f"**{i}. {img.label}**  （score={img.score:.3f}）")
            if img.uri:
                p = Path(img.uri)
                if p.exists():
                    st.image(str(p), caption=img.content[:80] if img.content else None)
                else:
                    st.code(img.uri)
            if img.content:
                st.caption(img.content)

    with st.expander("调试信息 / 证据列表"):
        st.json(resp.evidence.debug)
        st.write("文本证据：")
        st.write([e.__dict__ for e in resp.evidence.text_evidence])
        st.write("图片证据：")
        st.write([e.__dict__ for e in resp.evidence.image_evidence])
