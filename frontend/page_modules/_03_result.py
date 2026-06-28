"""结果查看页面."""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent.resolve()
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import streamlit as st

from core.executor import ReviewExecutor


def render(executor: ReviewExecutor = None) -> None:
    """渲染结果查看页面."""
    if executor is None:
        executor = ReviewExecutor()

    st.title("📄 综述报告")

    task_id = st.session_state.get("current_task_id")
    if not task_id:
        st.warning("请先选择任务")
        if st.button("前往新建任务"):
            st.session_state.page = "topic"
            st.rerun()
        return

    result = executor.get_task_result(task_id)
    if not result:
        st.error(f"任务不存在: {task_id}")
        return

    if result.get("status") != "completed":
        st.warning("该任务尚未完成，请前往任务进度页查看。")
        if st.button("前往进度页"):
            st.session_state.page = "progress"
            st.rerun()
        return

    st.header(result.get("topic", "综述报告"))

    # 元信息
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("字数", result.get("word_count", 0))
    with col2:
        st.metric("引用数", result.get("citation_count", 0))
    with col3:
        st.metric("状态", "已完成")
    with col4:
        completed_at = result.get("completed_at")
        if completed_at:
            st.caption(f"完成时间: {completed_at}")

    st.divider()

    # Markdown 内容
    markdown_content = result.get("final_markdown", "")
    st.markdown(markdown_content, unsafe_allow_html=True)

    st.divider()

    # 下载按钮
    st.download_button(
        label="⬇️ 下载 Markdown",
        data=markdown_content,
        file_name=f"review_{task_id}.md",
        mime="text/markdown",
        use_container_width=True,
    )

    # 引用列表
    citations = result.get("citations", [])
    if citations:
        st.subheader("引用列表")
        for i, citation in enumerate(citations, 1):
            st.write(f"[{i}] {citation.get('title', '未知标题')}")

    # 反馈
    st.divider()
    st.subheader("反馈")
    feedback = st.text_area("对本次综述的反馈", placeholder="请输入您的建议...")
    if st.button("提交反馈"):
        # 将反馈存入任务记录
        try:
            executor._collection.update_one(
                {"task_id": task_id},
                {"$set": {"feedback": feedback, "updated_at": executor._now()}},
            )
            st.success("反馈已提交")
        except Exception as e:
            st.error(f"提交失败: {e}")
