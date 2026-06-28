"""主题输入页面."""

import sys
import threading
from pathlib import Path

project_root = Path(__file__).parent.parent.parent.resolve()
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import streamlit as st

from core.executor import ReviewExecutor


def render(executor: ReviewExecutor = None) -> None:
    """渲染主题输入页面."""
    if executor is None:
        executor = ReviewExecutor()

    st.title("📝 开始新的文献综述")
    st.caption("输入研究主题，DeepReview 将自动检索、分析并生成综述报告。")

    topic = st.text_area(
        "研究主题",
        placeholder="例如：大语言模型在医疗诊断中的应用",
        height=100,
    )

    with st.expander("⚙️ 高级选项"):
        col1, col2 = st.columns(2)
        with col1:
            strategy = st.selectbox(
                "检索策略",
                options=["auto", "keyword", "vector", "hybrid"],
                format_func=lambda x: {
                    "auto": "自动选择",
                    "keyword": "关键词检索",
                    "vector": "向量检索",
                    "hybrid": "混合检索",
                }[x],
            )
        with col2:
            max_papers = st.slider("最大论文数", min_value=10, max_value=50, value=20, step=5)

        col3, col4 = st.columns(2)
        with col3:
            language = st.selectbox("输出语言", options=["zh", "en"], format_func=lambda x: "中文" if x == "zh" else "English")
        with col4:
            deep_analysis = st.checkbox("深度分析（解析 PDF 全文）", value=False)

    if st.button("开始生成综述", type="primary", use_container_width=True):
        if not topic or not topic.strip():
            st.error("请输入研究主题")
            return

        config = {
            "strategy": None if strategy == "auto" else strategy,
            "max_papers": max_papers,
            "language": language,
            "deep_analysis": deep_analysis,
            "style": "academic",
        }

        progress_text = st.empty()
        progress_text.info("正在创建任务并启动工作流...")

        result = {"task_id": None, "error": None}

        def run():
            try:
                result["task_id"] = executor.start_task(topic.strip(), config)
            except Exception as e:
                result["error"] = str(e)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        thread.join()

        if result["error"]:
            progress_text.error(f"启动失败: {result['error']}")
            return

        progress_text.success("任务已启动！")
        st.session_state.current_task_id = result["task_id"]
        st.session_state.page = "progress"
        st.rerun()

    st.divider()
    st.subheader("最近任务")

    tasks = executor.list_tasks(limit=5)
    if not tasks:
        st.info("暂无任务")
        return

    for task in tasks:
        status_label = {
            "pending": "⏳ 待处理",
            "retrieving": "🔍 检索中",
            "analyzing": "🧠 分析中",
            "synthesizing": "✍️ 综述中",
            "reviewing": "👤 待确认",
            "completed": "✅ 已完成",
            "failed": "❌ 失败",
        }.get(task["status"], task["status"])

        col1, col2, col3 = st.columns([3, 1, 1])
        with col1:
            st.write(f"**{task['topic']}**")
            st.caption(task.get("created_at", ""))
        with col2:
            st.write(status_label)
        with col3:
            if st.button("打开", key=f"recent_{task['task_id']}"):
                st.session_state.current_task_id = task["task_id"]
                st.session_state.page = (
                    "result" if task["status"] == "completed" else "progress"
                )
                st.rerun()
