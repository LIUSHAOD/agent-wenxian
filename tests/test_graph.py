"""LangGraph 工作流集成测试.

使用 mock 替换外部依赖，验证图结构、中断节点和 happy path。
"""

import sys
import uuid
from pathlib import Path
from unittest.mock import MagicMock, patch

project_root = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(project_root))

from contextlib import ExitStack

from langgraph.types import Command

from graph.builder import build_graph


def _make_router_mock():
    router = MagicMock()
    router.route.return_value = {
        "strategy": "keyword",
        "sub_topics": ["attention mechanism"],
        "max_papers": 5,
        "reasoning": "test",
    }
    return router


def _make_retriever_mock():
    retriever = MagicMock()
    retriever.retrieve.return_value = {
        "papers": [
            {
                "paper_id": "p1",
                "title": "Paper One",
                "abstract": "abstract one",
                "authors": ["A"],
                "pdf_url": "",
                "source": "arxiv",
                "published_date": None,
            },
            {
                "paper_id": "p2",
                "title": "Paper Two",
                "abstract": "abstract two",
                "authors": ["B"],
                "pdf_url": "",
                "source": "arxiv",
                "published_date": None,
            },
        ],
        "total_found": 2,
        "search_queries": ["arxiv: attention mechanism"],
        "strategy_used": "keyword",
    }
    return retriever


def _make_analyzer_mock():
    analyzer = MagicMock()

    def side_effect(paper, focus_areas=None, deep_analysis=False):
        return {
            "paper_id": paper["paper_id"],
            "title": paper["title"],
            "analysis": {
                "contribution": "contribution",
                "method": "method",
                "results": "results",
                "limitations": "limitations",
                "relevance_score": 0.9,
                "key_findings": ["finding1"],
            },
            "analyzed_at": "2026-01-01T00:00:00Z",
        }

    analyzer.analyze.side_effect = side_effect
    return analyzer


def _make_synthesizer_mock():
    synthesizer = MagicMock()
    synthesizer.synthesize.return_value = {
        "sections": [
            {"heading": "1. 引言", "content": "intro", "word_count": 2},
            {"heading": "2. 相关研究", "content": "related", "word_count": 2},
        ],
        "citations": [{"index": 1}],
        "total_word_count": 4,
        "markdown_content": "# Test Review\n\nintro\n\nrelated",
    }
    return synthesizer


def _initial_state(topic: str = "attention mechanism"):
    return {
        "topic": topic,
        "task_id": str(uuid.uuid4()),
        "config": {"style": "academic"},
        "current_paper_index": 0,
        "progress": {"total_papers": 0, "analyzed_papers": 0, "current_stage": ""},
    }


def _patched_agents():
    router = _make_router_mock()
    retriever = _make_retriever_mock()
    analyzer = _make_analyzer_mock()
    synthesizer = _make_synthesizer_mock()
    stack = ExitStack()
    stack.enter_context(patch("graph.nodes.router_agent", router))
    stack.enter_context(patch("graph.nodes.retriever_agent", retriever))
    stack.enter_context(patch("graph.nodes.analyzer_agent", analyzer))
    stack.enter_context(patch("graph.nodes.synthesizer_agent", synthesizer))
    stack.mocks = {
        "router": router,
        "retriever": retriever,
        "analyzer": analyzer,
        "synthesizer": synthesizer,
    }
    return stack

def test_graph_compiles():
    graph = build_graph()
    assert graph is not None
    expected_nodes = {
        "router",
        "human_confirm_strategy",
        "retriever",
        "human_confirm_papers",
        "analyzer",
        "human_confirm_analysis",
        "synthesizer",
        "human_confirm_draft",
        "final_output",
        "error_handler",
    }
    assert expected_nodes.issubset(set(graph.nodes.keys()))


def test_interrupt_nodes():
    with _patched_agents():
        graph = build_graph()
        thread_id = f"test-{uuid.uuid4()}"
        config = {"configurable": {"thread_id": thread_id}}

        graph.invoke(_initial_state(), config)
        current = graph.get_state(config)
        assert current.next[0] == "human_confirm_strategy"

        # interrupt payload 应包含策略信息
        assert current.tasks[0].interrupts[0].value["type"] == "strategy"


def test_happy_path():
    with _patched_agents():
        graph = build_graph()
        thread_id = f"test-{uuid.uuid4()}"
        config = {"configurable": {"thread_id": thread_id}}

        # 1. 启动到 strategy 确认
        final = graph.invoke(_initial_state(), config)
        assert final["strategy"] == "keyword"
        assert graph.get_state(config).next[0] == "human_confirm_strategy"

        # 2. 确认策略 -> 检索 -> papers 确认
        final = graph.invoke(Command(resume="确认"), config)
        assert len(final.get("retrieved_papers", [])) == 2
        assert graph.get_state(config).next[0] == "human_confirm_papers"

        # 3. 确认论文 -> 分析 -> analysis 确认
        final = graph.invoke(Command(resume="确认"), config)
        assert len(final.get("analysis_results", [])) == 2
        assert graph.get_state(config).next[0] == "human_confirm_analysis"

        # 4. 确认分析 -> 综述 -> draft 确认
        final = graph.invoke(Command(resume="确认"), config)
        assert final.get("final_markdown") is not None
        assert "Test Review" in final.get("final_markdown", "")
        assert graph.get_state(config).next[0] == "human_confirm_draft"

        # 5. 确认草稿 -> 最终输出
        final = graph.invoke(Command(resume="确认"), config)
        assert final.get("current_agent") == "final_output"


def test_strategy_revision():
    with _patched_agents() as ctx:
        graph = build_graph()
        thread_id = f"test-{uuid.uuid4()}"
        config = {"configurable": {"thread_id": thread_id}}

        graph.invoke(_initial_state(), config)
        # 请求修改策略，应重新路由并再次停在 human_confirm_strategy
        final = graph.invoke(Command(resume="修改策略"), config)
        assert graph.get_state(config).next[0] == "human_confirm_strategy"
        assert final.get("human_feedback") == "修改策略"
        # router.route 在初始运行和重新路由时各被调用一次
        assert ctx.mocks["router"].route.call_count == 2


def test_error_recovery():
    with _patched_agents() as ctx:
        # 模拟检索阶段失败
        ctx.mocks["retriever"].retrieve.side_effect = RuntimeError("检索服务不可用")

        graph = build_graph()
        thread_id = f"test-{uuid.uuid4()}"
        config = {"configurable": {"thread_id": thread_id}}

        # 启动到 strategy 确认
        graph.invoke(_initial_state(), config)

        # 确认策略后，retriever 会抛出异常
        final = graph.invoke(Command(resume="确认"), config)
        assert final.get("error_message") is not None
        assert "检索失败" in final.get("error_message", "")
        # 错误处理节点运行后图结束
        assert final.get("current_agent") == "error_handler"
        assert graph.get_state(config).next == ()


def test_reanalyze_resets_index():
    with _patched_agents() as ctx:
        graph = build_graph()
        thread_id = f"test-{uuid.uuid4()}"
        config = {"configurable": {"thread_id": thread_id}}

        # 完成分析到 analysis 确认节点
        graph.invoke(_initial_state(), config)
        graph.invoke(Command(resume="确认"), config)
        graph.invoke(Command(resume="确认"), config)

        state = graph.get_state(config)
        assert state.next[0] == "human_confirm_analysis"
        assert len(state.values["analysis_results"]) == 2

        analyze_call_count_before = ctx.mocks["analyzer"].analyze.call_count

        # 请求重新分析，应重置索引、清空旧结果并重新执行 analyzer
        final = graph.invoke(Command(resume="重新分析"), config)
        assert final.get("human_feedback") == "重新分析"
        # analyzer 被额外调用两次（两篇论文）
        assert ctx.mocks["analyzer"].analyze.call_count == analyze_call_count_before + 2
        # 重新分析后回到 analysis 确认节点，且结果数量仍为 2（不是 4）
        assert graph.get_state(config).next[0] == "human_confirm_analysis"
        assert len(graph.get_state(config).values["analysis_results"]) == 2


def main():
    print("Running graph tests...")
    test_graph_compiles()
    print("  test_graph_compiles passed")
    test_interrupt_nodes()
    print("  test_interrupt_nodes passed")
    test_strategy_revision()
    print("  test_strategy_revision passed")
    test_error_recovery()
    print("  test_error_recovery passed")
    test_reanalyze_resets_index()
    print("  test_reanalyze_resets_index passed")
    test_happy_path()
    print("  test_happy_path passed")
    print("All graph tests passed!")


if __name__ == "__main__":
    main()
