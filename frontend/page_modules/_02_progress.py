"""任务进度监控页面."""

import sys
from pathlib import Path

project_root = Path(__file__).parent.parent.parent.resolve()
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import streamlit as st

from core.executor import ReviewExecutor
from core.logging_config import get_recent_logs


def render(executor: ReviewExecutor = None) -> None:
    """渲染任务进度页面."""
    if executor is None:
        executor = ReviewExecutor()

    st.title("⏳ 任务进度")

    task_id = st.session_state.get("current_task_id")
    if not task_id:
        st.warning("请先创建任务")
        if st.button("前往新建任务"):
            st.session_state.page = "topic"
            st.rerun()
        return

    # 刷新按钮
    col1, col2 = st.columns([1, 4])
    with col1:
        if st.button("🔄 刷新", use_container_width=True):
            st.rerun()
    with col2:
        if st.button("📄 查看结果", use_container_width=True):
            st.session_state.page = "result"
            st.rerun()

    status = executor.get_task_status(task_id)
    if not status:
        st.error(f"任务不存在: {task_id}")
        return

    progress = status.get("progress", {})
    current_stage = progress.get("current_stage", "")
    current_agent = progress.get("current_agent", "")
    current_paper_title = progress.get("current_paper_title", "")
    total_papers = progress.get("total_papers", 0)
    analyzed_papers = progress.get("analyzed_papers", 0)

    # 阶段标题
    stage_labels = {
        "pending": "⏳ 等待开始",
        "routing": "🧭 正在规划检索策略...",
        "retrieving": "🔍 正在检索论文...",
        "analyzing": "🧠 正在分析论文...",
        "synthesizing": "✍️ 正在生成综述...",
        "waiting_for_strategy_confirmation": "👤 请确认检索策略",
        "waiting_for_papers_confirmation": "👤 请确认论文列表",
        "waiting_for_analysis_confirmation": "👤 请确认分析结果",
        "waiting_for_draft_confirmation": "👤 请确认综述草稿",
        "completed": "✅ 任务完成",
    }
    st.header(stage_labels.get(current_stage, current_stage))

    # 进度条
    if total_papers > 0:
        progress_value = min(analyzed_papers / total_papers, 1.0)
        st.progress(progress_value, text=f"已分析 {analyzed_papers} / {total_papers} 篇论文")
    else:
        st.progress(0.0, text="准备中...")

    # Agent 标签
    agent_labels = {
        "router": "🧭 路由 Agent",
        "retriever": "🔍 检索 Agent",
        "analyzer": "🧠 分析 Agent",
        "synthesizer": "✍️ 综述 Agent",
        "human": "👤 人工确认",
        "final_output": "📄 最终输出",
        "error_handler": "❌ 错误处理",
    }
    st.caption(f"当前: {agent_labels.get(current_agent, current_agent)}")

    if current_agent == "analyzer" and current_paper_title:
        st.caption(f"正在分析: {current_paper_title}")

    st.divider()

    # 人工确认界面
    if current_stage == "waiting_for_strategy_confirmation":
        _render_strategy_confirmation(executor, task_id, status)
    elif current_stage == "waiting_for_papers_confirmation":
        _render_papers_confirmation(executor, task_id, status)
    elif current_stage == "waiting_for_analysis_confirmation":
        _render_analysis_confirmation(executor, task_id, status)
    elif current_stage == "waiting_for_draft_confirmation":
        _render_draft_confirmation(executor, task_id, status)
    elif status.get("status") == "completed":
        st.success("综述已生成，点击上方“查看结果”查看详情。")
    elif status.get("status") == "failed":
        st.error(f"任务失败: {status.get('error_message', '未知错误')}")

    # 调试信息：检索策略与查询语句
    if current_stage not in {"pending", "routing"}:
        st.divider()
        st.subheader("检索详情")
        strategy = status.get("strategy", "")
        sub_topics = status.get("sub_topics", [])
        search_queries = status.get("search_queries", [])
        if strategy:
            st.write(f"**策略**: {strategy}")
        if sub_topics:
            st.write(f"**子主题**: {', '.join(sub_topics)}")
        if search_queries:
            with st.expander("搜索查询语句"):
                for q in search_queries:
                    st.code(q)
        else:
            st.caption("暂无搜索查询记录")

    # 论文列表
    if current_stage not in {"pending", "routing"} and total_papers > 0:
        st.divider()
        st.subheader(f"已检索论文 ({total_papers} 篇)")
        papers = status.get("retrieved_papers", [])
        if papers:
            for i, paper in enumerate(papers, 1):
                with st.expander(f"{i}. {paper.get('title', '未知标题')}"):
                    st.write(f"**作者**: {', '.join(paper.get('authors', []))}")
                    st.write(f"**来源**: {paper.get('source', '')}")
                    st.write(f"**摘要**: {paper.get('abstract', '')}")
        else:
            st.info("暂无论文数据")
    elif current_stage not in {"pending", "routing"}:
        st.divider()
        st.warning("未检索到任何论文。可能原因：\n"
                   "1. 子主题翻译/生成失败\n"
                   "2. ArXiv 网络或限流问题\n"
                   "3. 该主题在国际数据库中结果较少")

    # 错误信息展示
    error_message = status.get("error_message")
    if error_message:
        st.divider()
        st.error(f"**错误信息**: {error_message}")

    # 日志查看器
    st.divider()
    with st.expander("🐛 查看运行日志", expanded=bool(error_message)):
        st.text(get_recent_logs(lines=200))


def _render_strategy_confirmation(executor: ReviewExecutor, task_id: str, status: dict) -> None:
    st.info("请确认以下检索策略。")

    config = status.get("config", {})
    st.write(f"**主题**: {status.get('topic', '')}")
    st.write(f"**实际策略**: {status.get('strategy', '自动')}")
    st.write(f"**子主题**: {', '.join(status.get('sub_topics', []))}")
    st.write(f"**最大论文数**: {config.get('max_papers', 20)}")

    suffix = task_id[:8]
    if st.button("✅ 确认策略", key=f"submit_strategy_confirm_{suffix}", use_container_width=True):
        with st.spinner("处理中..."):
            executor.submit_human_feedback(task_id, "确认")
        st.rerun()

    with st.expander("🔄 重新规划策略"):
        modification = st.text_area(
            "修改建议",
            placeholder="例如：增加多模态方向",
            key=f"strategy_modification_{suffix}",
        )
        if st.button("提交重新规划", key=f"submit_strategy_change_{suffix}", use_container_width=True):
            feedback = f"修改{(' ' + modification) if modification else ''}"
            with st.spinner("处理中..."):
                executor.submit_human_feedback(task_id, feedback)
            st.rerun()


def _render_papers_confirmation(executor: ReviewExecutor, task_id: str, status: dict) -> None:
    st.info("请确认检索到的论文列表。")

    suffix = task_id[:8]
    if st.button("✅ 确认论文", key=f"submit_papers_confirm_{suffix}", use_container_width=True):
        with st.spinner("处理中..."):
            executor.submit_human_feedback(task_id, "确认")
        st.rerun()

    with st.expander("➕ 补充检索"):
        supplement_query = st.text_area(
            "补充关键词",
            placeholder="例如：transformer",
            key=f"papers_supplement_{suffix}",
        )
        if st.button("提交补充检索", key=f"submit_papers_supplement_{suffix}", use_container_width=True):
            feedback = f"补充 {supplement_query}" if supplement_query else "补充"
            with st.spinner("处理中..."):
                executor.submit_human_feedback(task_id, feedback)
            st.rerun()


def _render_analysis_confirmation(executor: ReviewExecutor, task_id: str, status: dict) -> None:
    st.info("请确认论文分析结果。")

    suffix = task_id[:8]
    col1, col2 = st.columns(2)
    with col1:
        if st.button("✅ 确认分析", key=f"submit_analysis_confirm_{suffix}", use_container_width=True):
            with st.spinner("处理中..."):
                executor.submit_human_feedback(task_id, "确认")
            st.rerun()
    with col2:
        if st.button("🔄 重新分析", key=f"submit_analysis_reanalyze_{suffix}", use_container_width=True):
            with st.spinner("处理中..."):
                executor.submit_human_feedback(task_id, "重新分析")
            st.rerun()


def _render_draft_confirmation(executor: ReviewExecutor, task_id: str, status: dict) -> None:
    st.info("请确认综述草稿。")

    result = executor.get_task_result(task_id)
    if result and result.get("final_markdown"):
        st.markdown(result["final_markdown"])

    suffix = task_id[:8]
    if st.button("✅ 确认草稿", key=f"submit_draft_confirm_{suffix}", use_container_width=True):
        with st.spinner("处理中..."):
            executor.submit_human_feedback(task_id, "确认")
        st.rerun()

    with st.expander("📝 修改草稿"):
        refinement = st.text_area(
            "修改建议",
            placeholder="例如：增加实验对比部分",
            key=f"draft_refinement_{suffix}",
        )
        if st.button("提交修改", key=f"submit_draft_refine_{suffix}", use_container_width=True):
            feedback = f"修改{(' ' + refinement) if refinement else ''}"
            with st.spinner("处理中..."):
                executor.submit_human_feedback(task_id, feedback)
            st.rerun()
