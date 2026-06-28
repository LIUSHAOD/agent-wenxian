"""LangGraph 边路由逻辑."""

import logging

from graph.state import ReviewState

logger = logging.getLogger(__name__)


def should_continue_analysis(state: ReviewState) -> str:
    """判断分析 Agent 是否继续分析下一篇论文.

    如果存在 error_message，返回 "error_handler"。
    如果 current_paper_index < len(retrieved_papers)，返回 "analyzer" 继续分析。
    否则返回 "human_confirm_analysis"。
    """
    if state.get("error_message"):
        return "error_handler"

    current = state.get("current_paper_index", 0)
    total = len(state.get("retrieved_papers", []))

    if current < total:
        return "analyzer"
    return "human_confirm_analysis"


def route_after_human_strategy(state: ReviewState) -> str:
    """用户在 human_confirm_strategy 节点确认后的路由.

    如果存在 error_message，返回 "error_handler"。
    如果 human_feedback 包含 '修改' 或 'change'，返回 "router" 重新路由。
    否则返回 "retriever" 开始检索。
    """
    if state.get("error_message"):
        return "error_handler"

    feedback = state.get("human_feedback", "")
    if feedback and ("修改" in feedback or "change" in feedback.lower()):
        return "router"
    return "retriever"


def route_after_human_papers(state: ReviewState) -> str:
    """用户在 human_confirm_papers 节点确认后的路由.

    如果存在 error_message，返回 "error_handler"。
    如果 human_feedback 包含 '补充' 或 'more'，返回 "retriever" 补充检索。
    否则返回 "analyzer" 开始分析。
    """
    if state.get("error_message"):
        return "error_handler"

    feedback = state.get("human_feedback", "")
    if feedback and ("补充" in feedback or "more" in feedback.lower()):
        return "retriever"
    return "analyzer"


def route_after_human_analysis(state: ReviewState) -> str:
    """用户在 human_confirm_analysis 节点确认后的路由.

    如果存在 error_message，返回 "error_handler"。
    如果 human_feedback 包含 '重新' 或 'reanalyze'，返回 "analyzer" 重新分析。
    否则返回 "synthesizer" 生成综述。
    """
    if state.get("error_message"):
        return "error_handler"

    feedback = state.get("human_feedback", "")
    if feedback and ("重新" in feedback or "reanalyze" in feedback.lower()):
        # 继续分析循环，从当前索引继续
        return "analyzer"
    return "synthesizer"


def route_after_human_draft(state: ReviewState) -> str:
    """用户在 human_confirm_draft 节点确认后的路由.

    如果存在 error_message，返回 "error_handler"。
    如果 human_feedback 包含 '修改' 或 'refine'，返回 "synthesizer" 修改综述。
    否则返回 "final_output"。
    """
    if state.get("error_message"):
        return "error_handler"

    feedback = state.get("human_feedback", "")
    if feedback and ("修改" in feedback or "refine" in feedback.lower()):
        return "synthesizer"
    return "final_output"


def route_on_error(state: ReviewState) -> str:
    """全局错误路由.

    如果 state 中有 error_message，返回 "error_handler"。
    这个函数可以作为固定边的入口守卫使用。
    """
    if state.get("error_message"):
        return "error_handler"
    return "__continue__"
