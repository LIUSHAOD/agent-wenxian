"""LangGraph 图构建与编译."""

import logging
from typing import Optional

from langgraph.graph import END, START, StateGraph

from core.checkpoint import MongoDBCheckpointSaver
from graph.edges import (
    route_after_human_analysis,
    route_after_human_draft,
    route_after_human_papers,
    route_after_human_strategy,
    route_on_error,
    should_continue_analysis,
)
from graph.nodes import (
    analyzer_node,
    error_handler_node,
    final_output_node,
    human_confirm_analysis_node,
    human_confirm_draft_node,
    human_confirm_papers_node,
    human_confirm_strategy_node,
    retriever_node,
    router_node,
    synthesizer_node,
)
from graph.state import ReviewState

logger = logging.getLogger(__name__)


def build_graph():
    """构建并编译 DeepReview 工作流图.

    使用 MongoDBCheckpointSaver 持久化 checkpoint，
    支持 interrupt 断点续传，且 Streamlit 重启后状态不丢失。
    """
    builder = StateGraph(ReviewState)

    # 添加节点
    builder.add_node("router", router_node)
    builder.add_node("human_confirm_strategy", human_confirm_strategy_node)
    builder.add_node("retriever", retriever_node)
    builder.add_node("human_confirm_papers", human_confirm_papers_node)
    builder.add_node("analyzer", analyzer_node)
    builder.add_node("human_confirm_analysis", human_confirm_analysis_node)
    builder.add_node("synthesizer", synthesizer_node)
    builder.add_node("human_confirm_draft", human_confirm_draft_node)
    builder.add_node("final_output", final_output_node)
    builder.add_node("error_handler", error_handler_node)

    # 添加边
    builder.add_edge(START, "router")

    # router 后：无错误 -> 人工确认策略，有错误 -> 错误处理
    builder.add_conditional_edges(
        "router",
        route_on_error,
        {
            "__continue__": "human_confirm_strategy",
            "error_handler": "error_handler",
        },
    )

    # 人工确认策略后：确认 -> 检索，修改 -> 重新路由
    builder.add_conditional_edges(
        "human_confirm_strategy",
        route_after_human_strategy,
        {
            "retriever": "retriever",
            "router": "router",
            "error_handler": "error_handler",
        },
    )

    # retriever 后：无错误 -> 人工确认论文，有错误 -> 错误处理
    builder.add_conditional_edges(
        "retriever",
        route_on_error,
        {
            "__continue__": "human_confirm_papers",
            "error_handler": "error_handler",
        },
    )

    # 人工确认论文后：确认 -> 分析，补充 -> 重新检索
    builder.add_conditional_edges(
        "human_confirm_papers",
        route_after_human_papers,
        {
            "analyzer": "analyzer",
            "retriever": "retriever",
            "error_handler": "error_handler",
        },
    )

    # 分析循环：还有论文 -> 继续分析，完成 -> 人工确认，有错误 -> 错误处理
    builder.add_conditional_edges(
        "analyzer",
        should_continue_analysis,
        {
            "analyzer": "analyzer",
            "human_confirm_analysis": "human_confirm_analysis",
            "error_handler": "error_handler",
        },
    )

    # 人工确认分析后：确认 -> 综述，重新分析 -> 分析
    builder.add_conditional_edges(
        "human_confirm_analysis",
        route_after_human_analysis,
        {
            "synthesizer": "synthesizer",
            "analyzer": "analyzer",
            "error_handler": "error_handler",
        },
    )

    # synthesizer 后：无错误 -> 人工确认草稿，有错误 -> 错误处理
    builder.add_conditional_edges(
        "synthesizer",
        route_on_error,
        {
            "__continue__": "human_confirm_draft",
            "error_handler": "error_handler",
        },
    )

    # 人工确认综述后：确认 -> 最终输出，修改 -> 综述
    builder.add_conditional_edges(
        "human_confirm_draft",
        route_after_human_draft,
        {
            "final_output": "final_output",
            "synthesizer": "synthesizer",
            "error_handler": "error_handler",
        },
    )

    builder.add_edge("final_output", END)
    builder.add_edge("error_handler", END)

    # 编译图；使用 MongoDB 持久化 checkpoint，避免 Streamlit 重启丢失状态
    checkpointer = MongoDBCheckpointSaver()
    graph = builder.compile(checkpointer=checkpointer)

    return graph


def get_current_state(graph, thread_id: str) -> Optional[dict]:
    """查询指定 thread 的当前状态."""
    try:
        state = graph.get_state({"configurable": {"thread_id": thread_id}})
        if state:
            return state.values
        return None
    except Exception as e:
        logger.warning("获取状态失败: %s", e)
        return None
