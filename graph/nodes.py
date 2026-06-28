"""LangGraph 节点函数定义."""

import logging
import re
from typing import Optional

from langgraph.types import interrupt

from agents.analyzer_agent import AnalyzerAgent
from agents.retriever_agent import RetrieverAgent
from agents.router_agent import RouterAgent
from agents.synthesizer_agent import SynthesizerAgent
from graph.state import ReviewState

logger = logging.getLogger(__name__)


def _parse_supplement_query(feedback: str) -> list[str]:
    """从用户反馈中提取补充检索的查询词.

    支持格式:
    - 补充 transformer
    - 补充 transformer 和 bert
    - 补充 transformer, bert
    - more transformer
    """
    if not feedback:
        return []

    # 去掉确认类词，避免误解析
    if feedback.strip() in {"确认", "ok", "OK", "确认论文", "确认列表"}:
        return []

    # 匹配"补充 xxx"或"more xxx"
    match = re.search(r"(?:补充|more)\s*[:：]?\s*(.+)", feedback, re.IGNORECASE)
    if not match:
        return []

    query_text = match.group(1).strip()
    if not query_text:
        return []

    # 按中文/英文常见分隔符拆分
    queries = [q.strip() for q in re.split(r"[,，和、&]", query_text) if q.strip()]
    return queries


# 初始化各 Agent（可复用实例）
router_agent = RouterAgent()
retriever_agent = RetrieverAgent()
analyzer_agent = AnalyzerAgent()
synthesizer_agent = SynthesizerAgent()

# 初始化各 Agent（可复用实例）
router_agent = RouterAgent()
retriever_agent = RetrieverAgent()
analyzer_agent = AnalyzerAgent()
synthesizer_agent = SynthesizerAgent()


def _update_progress(
    state: ReviewState,
    total_papers: Optional[int] = None,
    analyzed_papers: Optional[int] = None,
    current_stage: Optional[str] = None,
    current_agent: Optional[str] = None,
) -> dict:
    """更新进度字段."""
    progress = state.get("progress", {}).copy()
    if total_papers is not None:
        progress["total_papers"] = total_papers
    if analyzed_papers is not None:
        progress["analyzed_papers"] = analyzed_papers
    if current_stage is not None:
        progress["current_stage"] = current_stage

    updates = {"progress": progress}
    if current_agent:
        updates["current_agent"] = current_agent
    return updates


def router_node(state: ReviewState) -> dict:
    """路由节点：分析主题，确定检索策略."""
    try:
        topic = state.get("topic", "")
        if not topic:
            raise ValueError("主题不能为空")

        config = state.get("config", {})
        result = router_agent.route(topic, preferences=config)

        return {
            **result,
            "current_agent": "router",
            "next_step": "human_confirm_strategy",
            **_update_progress(state, current_stage="routing", current_agent="router"),
        }
    except Exception as e:
        logger.error("router_node 异常: %s", e)
        return {"error_message": f"路由失败: {e}", "next_step": "error_handler"}


def human_confirm_strategy_node(state: ReviewState) -> dict:
    """人工确认策略节点：暂停并等待用户确认检索策略."""
    feedback = interrupt(
        {
            "type": "strategy",
            "message": "请确认检索策略",
            "strategy": state.get("strategy"),
            "sub_topics": state.get("sub_topics", []),
            "max_papers": state.get("max_papers", 20),
        }
    )
    return {
        "human_feedback": feedback,
        **_update_progress(
            state,
            current_stage="waiting_for_strategy_confirmation",
            current_agent="human",
        ),
    }


def retriever_node(state: ReviewState) -> dict:
    """检索节点：执行论文检索，支持补充检索."""
    try:
        strategy = state.get("strategy", "hybrid")
        sub_topics = state.get("sub_topics", [])
        max_papers = state.get("max_papers", 20)

        if not sub_topics:
            raise ValueError("子主题列表为空")

        feedback = state.get("human_feedback", "")
        supplement_queries = _parse_supplement_query(feedback)
        is_supplement = bool(supplement_queries)

        if is_supplement:
            logger.info("执行补充检索: %s", supplement_queries)
            search_topics = supplement_queries
            # 补充检索时数量放宽，但不超过 max_papers
            search_max_papers = max_papers
        else:
            search_topics = sub_topics
            search_max_papers = max_papers

        result = retriever_agent.retrieve(
            strategy, search_topics, search_max_papers
        )

        if not result["papers"]:
            raise RuntimeError(
                f"未检索到任何论文。尝试的查询: {result.get('search_queries', [])}"
            )

        # 补充检索时，合并已有论文并去重
        retrieved_papers = result["papers"]
        search_queries = result["search_queries"]
        if is_supplement:
            existing_papers = state.get("retrieved_papers", [])
            merged_papers = existing_papers + retrieved_papers
            retrieved_papers = retriever_agent._deduplicate_papers(merged_papers)
            search_queries = list(
                set(state.get("search_queries", []) + search_queries)
            )
            logger.info(
                "补充检索合并后: 原有 %d 篇 + 新增 %d 篇 = 去重后 %d 篇",
                len(existing_papers),
                len(result["papers"]),
                len(retrieved_papers),
            )

        return {
            "retrieved_papers": retrieved_papers,
            "search_queries": search_queries,
            "current_agent": "retriever",
            "next_step": "human_confirm_papers",
            **_update_progress(
                state,
                total_papers=len(retrieved_papers),
                current_stage="retrieving",
                current_agent="retriever",
            ),
        }
    except Exception as e:
        logger.error("retriever_node 异常: %s", e)
        return {"error_message": f"检索失败: {e}", "next_step": "error_handler"}


def human_confirm_papers_node(state: ReviewState) -> dict:
    """人工确认论文列表节点：暂停并等待用户确认论文列表."""
    feedback = interrupt(
        {
            "type": "papers",
            "message": "请确认检索到的论文列表",
            "papers": state.get("retrieved_papers", []),
            "search_queries": state.get("search_queries", []),
        }
    )
    return {
        "human_feedback": feedback,
        **_update_progress(
            state,
            current_stage="waiting_for_papers_confirmation",
            current_agent="human",
        ),
    }


def analyzer_node(state: ReviewState) -> dict:
    """分析节点：逐篇分析论文."""
    try:
        papers = state.get("retrieved_papers", [])
        current = state.get("current_paper_index", 0)

        if current >= len(papers):
            return {
                "current_agent": "analyzer",
                "next_step": "human_confirm_analysis",
            }

        paper = papers[current]
        config = state.get("config", {})
        deep_analysis = bool(config.get("deep_analysis", False))
        result = analyzer_agent.analyze(paper, deep_analysis=deep_analysis)

        next_index = current + 1
        return {
            "analysis_results": [result],
            "current_paper_index": next_index,
            "current_agent": "analyzer",
            "current_paper_title": paper.get("title", ""),
            "next_step": "should_continue_analysis",
            **_update_progress(
                state,
                analyzed_papers=next_index,
                current_stage="analyzing",
                current_agent="analyzer",
            ),
        }
    except Exception as e:
        logger.error("analyzer_node 异常: %s", e)
        return {"error_message": f"分析失败: {e}", "next_step": "error_handler"}


def human_confirm_analysis_node(state: ReviewState) -> dict:
    """人工确认分析结果节点：暂停并等待用户确认分析结果."""
    feedback = interrupt(
        {
            "type": "analysis",
            "message": "请确认论文分析结果",
            "analysis_results": state.get("analysis_results", []),
        }
    )

    updates = {
        "human_feedback": feedback,
        **_update_progress(
            state,
            current_stage="waiting_for_analysis_confirmation",
            current_agent="human",
        ),
    }

    # 如果用户要求重新分析，重置当前论文索引并清空已有分析结果
    if feedback and ("重新" in feedback or "reanalyze" in feedback.lower()):
        updates["current_paper_index"] = 0
        updates["progress"]["analyzed_papers"] = 0
        updates["analysis_results"] = [{"__replace__": True}]

    return updates


def synthesizer_node(state: ReviewState) -> dict:
    """综述节点：整合分析结果生成 Markdown."""
    try:
        analysis_results = state.get("analysis_results", [])
        topic = state.get("topic", "")
        config = state.get("config", {})
        style = config.get("style", "academic")

        if not analysis_results:
            raise ValueError("没有分析结果，无法生成综述")

        result = synthesizer_agent.synthesize(analysis_results, topic, style)

        return {
            "draft_sections": result["sections"],
            "final_markdown": result["markdown_content"],
            "citations": result["citations"],
            "current_agent": "synthesizer",
            "next_step": "human_confirm_draft",
            **_update_progress(
                state,
                current_stage="synthesizing",
                current_agent="synthesizer",
            ),
        }
    except Exception as e:
        logger.error("synthesizer_node 异常: %s", e)
        return {"error_message": f"综述生成失败: {e}", "next_step": "error_handler"}


def human_confirm_draft_node(state: ReviewState) -> dict:
    """人工确认综述草稿节点：暂停并等待用户确认综述草稿."""
    feedback = interrupt(
        {
            "type": "draft",
            "message": "请确认综述草稿",
            "final_markdown": state.get("final_markdown", ""),
            "citations": state.get("citations", []),
        }
    )
    return {
        "human_feedback": feedback,
        **_update_progress(
            state,
            current_stage="waiting_for_draft_confirmation",
            current_agent="human",
        ),
    }


def final_output_node(state: ReviewState) -> dict:
    """最终输出节点：整理结果并结束."""
    try:
        final_markdown = state.get("final_markdown", "")
        citations = state.get("citations", [])

        # 可以在这里添加后置处理，如生成下载链接、统计字数等
        return {
            "final_markdown": final_markdown,
            "citations": citations,
            "current_agent": "final_output",
            "next_step": "END",
            **_update_progress(
                state,
                current_stage="completed",
                current_agent="final_output",
            ),
        }
    except Exception as e:
        logger.error("final_output_node 异常: %s", e)
        return {"error_message": f"最终输出失败: {e}", "next_step": "error_handler"}


def error_handler_node(state: ReviewState) -> dict:
    """错误处理节点."""
    error_message = state.get("error_message", "未知错误")
    logger.error("工作流错误: %s", error_message)
    return {
        "error_message": error_message,
        "current_agent": "error_handler",
        "next_step": "END",
    }
