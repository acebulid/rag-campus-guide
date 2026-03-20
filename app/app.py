# 只做一个极简前端：

# （一）输入文本  
# （二）上传图片  
# （三）显示检索结果

# 不要在前端里写复杂逻辑。

"""
校园图文统一检索系统 - Streamlit 前端

修复说明
--------
原始问题：
  1. "another operation is in progress"
     ── asyncpg 连接在同一 loop 中被重复复用，前一个操作未结束就发起新操作。
  2. "Event loop is closed"
     ── asyncio.run() 执行完毕会自动关闭 loop，asyncpg 连接池绑定的 loop
        随之失效，下次调用时崩溃。

根本原因：
  Streamlit 是同步框架，每次用户交互都是一次全脚本重跑（rerun）。
  在 session_state 里缓存异步对象（loop、pool、service）极易导致
  "对象属于已关闭/已销毁的 loop"问题。

解决方案：专用后台线程 + 独立 Event Loop
  • 在应用启动时创建一个"永久后台线程"，线程内运行一个永不关闭的 event loop。
  • 所有异步调用通过 asyncio.run_coroutine_threadsafe() 提交到该线程，
    主线程同步等待结果。
  • 连接池在后台线程的 loop 中初始化，始终在同一个 loop 里使用，
    彻底避免跨 loop 的对象共享。
  • 这是在同步框架中安全使用 asyncio + asyncpg 的标准做法。
"""

import asyncio
import threading
from concurrent.futures import Future
from pathlib import Path
from typing import List

import streamlit as st

from config.settings import settings
from infra.db.postgres import init_pool
from services.retrieval_service import RetrievalService


# ---------------------------------------------------------------------------
# 后台异步线程：整个进程只创建一次
# ---------------------------------------------------------------------------

def _start_background_loop() -> asyncio.AbstractEventLoop:
    """
    创建并在独立线程中运行一个永久 event loop。
    返回该 loop 供主线程使用 run_coroutine_threadsafe()。
    """
    loop = asyncio.new_event_loop()

    def _run():
        asyncio.set_event_loop(loop)
        loop.run_forever()

    t = threading.Thread(target=_run, daemon=True, name="async-worker")
    t.start()
    return loop


# 利用 st.cache_resource 保证整个进程只初始化一次（跨所有 session 共享）
@st.cache_resource
def get_background_loop() -> asyncio.AbstractEventLoop:
    return _start_background_loop()


@st.cache_resource
def get_service() -> "RetrievalService":
    """
    在后台 loop 中初始化连接池，然后创建 RetrievalService。
    cache_resource 保证全进程单例，且只在后台 loop 中构建，不会跨 loop。
    """
    loop = get_background_loop()
    future: Future = asyncio.run_coroutine_threadsafe(init_pool(), loop)
    future.result(timeout=30)  # 等待连接池就绪，超时抛异常
    return RetrievalService()


def run_async(coro, timeout: int = 60):
    """
    在后台永久 loop 中执行协程，主线程同步阻塞等待结果。
    全程只有一个 loop，asyncpg 连接池不会遇到 "wrong loop" 问题。
    """
    loop = get_background_loop()
    future: Future = asyncio.run_coroutine_threadsafe(coro, loop)
    return future.result(timeout=timeout)


# ---------------------------------------------------------------------------
# 页面配置
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title=settings.STREAMLIT_PAGE_TITLE,
    page_icon="🎓",
    layout="wide",
)

st.title("🎓 校园图文统一检索系统")
st.caption("支持：文本查全库 · 文本查图片 · 文本查文本 · 图片查图片 · 图片查文本")

# ---------------------------------------------------------------------------
# 初始化 Service（全进程单例，首次调用时建连接池）
# ---------------------------------------------------------------------------

try:
    service = get_service()
except Exception as e:
    st.error(f"服务初始化失败，请检查数据库配置：{e}")
    st.stop()

# ---------------------------------------------------------------------------
# 侧边栏
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("检索参数")
    top_k = st.slider(
        "返回条数 top_k",
        min_value=1,
        max_value=10,
        value=settings.DEFAULT_TOP_K,
        step=1,
    )
    st.markdown("---")
    st.write("模型：", settings.CLIP_MODEL_NAME)
    st.write("设备：", service.embedder.device)
    st.write("向量维度：", settings.EMBEDDING_DIM)


# ---------------------------------------------------------------------------
# 结果渲染
# ---------------------------------------------------------------------------

def render_results(title: str, results: List):
    st.subheader(title)

    if not results:
        st.info("没有检索到结果")
        return

    for i, item in enumerate(results, start=1):
        with st.container(border=True):
            st.markdown(f"**[{i}] {item.label}**")
            col1, col2 = st.columns(2)
            col1.write(f"类型：{item.type}")
            col2.write(f"分数：{item.score:.4f}")

            if item.content:
                st.write(f"内容：{item.content}")

            if item.uri:
                st.write(f"路径：{item.uri}")
                try:
                    image_path = Path(item.uri)
                    if image_path.exists():
                        st.image(
                            str(image_path),
                            caption=item.label,
                            use_container_width=True,
                        )
                except Exception as e:
                    st.warning(f"图片预览失败：{e}")

            if item.metadata:
                with st.expander("metadata"):
                    st.json(item.metadata)


# ---------------------------------------------------------------------------
# 主体：两个 Tab
# ---------------------------------------------------------------------------

tab1, tab2 = st.tabs(["文本检索", "图片检索"])

# ── Tab 1：文本检索 ──────────────────────────────────────────────────────────
with tab1:
    st.subheader("文本检索")

    text_query = st.text_input(
        "输入文本查询",
        placeholder="例如：校门 / 主楼 / 图书馆 / 校园交通便利",
    )

    text_mode = st.selectbox(
        "检索模式",
        options=["文本查全库", "文本查图片", "文本查文本"],
        index=0,
    )

    if st.button("开始文本检索", use_container_width=True):
        if not text_query.strip():
            st.warning("请输入文本查询内容")
        else:
            try:
                with st.spinner("正在检索..."):
                    mode_map = {
                        "文本查全库": service.search_all_by_text,
                        "文本查图片": service.search_images_by_text,
                        "文本查文本": service.search_texts_by_text,
                    }
                    results = run_async(mode_map[text_mode](text_query, top_k=top_k))
                render_results(text_mode, results)
            except Exception as e:
                st.error(f"文本检索失败：{e}")

# ── Tab 2：图片检索 ──────────────────────────────────────────────────────────
with tab2:
    st.subheader("图片检索")

    uploaded_file = st.file_uploader(
        "上传图片",
        type=["png", "jpg", "jpeg", "webp"],
        accept_multiple_files=False,
    )

    image_mode = st.selectbox(
        "检索模式 ",
        options=["图片查图片", "图片查文本"],
        index=0,
    )

    if uploaded_file is not None:
        st.image(uploaded_file, caption="查询图片", use_container_width=True)

    if st.button("开始图片检索", use_container_width=True):
        if uploaded_file is None:
            st.warning("请先上传图片")
        else:
            try:
                # 在按钮回调里读取字节，避免文件指针状态问题
                image_bytes = uploaded_file.getvalue()

                with st.spinner("正在检索..."):
                    mode_map = {
                        "图片查图片": lambda: service.search_images_by_image(
                            image_bytes=image_bytes, top_k=top_k
                        ),
                        "图片查文本": lambda: service.search_texts_by_image(
                            image_bytes=image_bytes, top_k=top_k
                        ),
                    }
                    results = run_async(mode_map[image_mode]())
                render_results(image_mode, results)
            except Exception as e:
                st.error(f"图片检索失败：{e}")

# ---------------------------------------------------------------------------
st.markdown("---")
st.caption("当前版本：单表 nodes + 单列 embedding + CLIP 统一图文向量检索")