"""LangGraph State 定义."""

from typing import Annotated, List, Optional

import operator
from typing_extensions import TypedDict

from langgraph.graph import MessagesState


def _analysis_results_reducer(old: List[dict], new: List[dict]) -> List[dict]:
    """累加分析结果；若新列表首元素含 __replace__ 哨兵，则替换整体列表."""
    if new and isinstance(new[0], dict) and new[0].get("__replace__"):
        return list(new[1:])
    return list(old) + list(new)


class ReviewState(MessagesState):
    """DeepReview 工作流状态定义.

    继承自 MessagesState，包含 messages 字段用于存储对话历史。
    使用 Annotated[..., operator.add] 的字段会在节点返回时被追加而非覆盖。
    """

    # 基础信息
    topic: str
    task_id: str
    config: dict

    # 路由结果
    strategy: Optional[str]
    sub_topics: List[str]
    max_papers: int

    # 检索结果
    retrieved_papers: Annotated[List[dict], operator.add]
    search_queries: List[str]

    # 分析结果
    analysis_results: Annotated[List[dict], _analysis_results_reducer]
    current_paper_index: int

    # 综述结果
    draft_sections: List[dict]
    final_markdown: Optional[str]
    citations: List[dict]

    # 控制流
    current_agent: str
    next_step: str
    human_feedback: Optional[str]
    error_message: Optional[str]

    # 进度
    progress: dict  # {"total_papers": 0, "analyzed_papers": 0, "current_stage": ""}
