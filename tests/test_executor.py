"""ReviewExecutor 单元测试.

使用 mock 替换外部 Agent，验证任务创建、状态查询、反馈提交流程。
"""

import sys
import uuid
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import MagicMock, patch

project_root = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(project_root))

from core.executor import ReviewExecutor


def _make_mocks():
    router = MagicMock()
    router.route.return_value = {
        "strategy": "keyword",
        "sub_topics": ["test topic"],
        "max_papers": 3,
        "reasoning": "test",
    }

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
            }
        ],
        "total_found": 1,
        "search_queries": ["q1"],
        "strategy_used": "keyword",
    }

    analyzer = MagicMock()
    analyzer.analyze.return_value = {
        "paper_id": "p1",
        "title": "Paper One",
        "analysis": {
            "contribution": "c",
            "method": "m",
            "results": "r",
            "limitations": "l",
            "relevance_score": 0.9,
            "key_findings": ["f1"],
        },
        "analyzed_at": "2026-01-01T00:00:00Z",
    }

    synthesizer = MagicMock()
    synthesizer.synthesize.return_value = {
        "sections": [{"heading": "H", "content": "C", "word_count": 1}],
        "citations": [{"index": 1}],
        "total_word_count": 1,
        "markdown_content": "# Final Review",
    }

    return {
        "router": router,
        "retriever": retriever,
        "analyzer": analyzer,
        "synthesizer": synthesizer,
    }


def _patched_agents():
    mocks = _make_mocks()
    stack = ExitStack()
    stack.enter_context(patch("graph.nodes.router_agent", mocks["router"]))
    stack.enter_context(patch("graph.nodes.retriever_agent", mocks["retriever"]))
    stack.enter_context(patch("graph.nodes.analyzer_agent", mocks["analyzer"]))
    stack.enter_context(patch("graph.nodes.synthesizer_agent", mocks["synthesizer"]))
    stack.mocks = mocks
    return stack


def test_executor_lifecycle():
    with _patched_agents():
        executor = ReviewExecutor()
        task_id = executor.start_task("test topic", {"style": "academic"})
        assert task_id
        assert uuid.UUID(task_id)

        status = executor.get_task_status(task_id)
        assert status is not None
        assert status["topic"] == "test topic"
        # 首次 invoke 应停在 human_confirm_strategy
        assert status["status"] == "reviewing"
        assert status["progress"]["current_stage"] == "waiting_for_strategy_confirmation"

        # 提交反馈继续
        executor.submit_human_feedback(task_id, "确认")
        status = executor.get_task_status(task_id)
        assert status["progress"]["current_stage"] == "waiting_for_papers_confirmation"

        executor.submit_human_feedback(task_id, "确认")
        status = executor.get_task_status(task_id)
        assert status["progress"]["current_stage"] == "waiting_for_analysis_confirmation"

        executor.submit_human_feedback(task_id, "确认")
        status = executor.get_task_status(task_id)
        assert status["progress"]["current_stage"] == "waiting_for_draft_confirmation"

        # 确认草稿，任务完成
        executor.submit_human_feedback(task_id, "确认")
        status = executor.get_task_status(task_id)
        assert status["status"] == "completed"

        result = executor.get_task_result(task_id)
        assert result is not None
        assert "# Final Review" in result["final_markdown"]
        assert result["citation_count"] == 1

        tasks = executor.list_tasks(limit=10)
        assert any(t["task_id"] == task_id for t in tasks)


def main():
    print("Running executor tests...")
    test_executor_lifecycle()
    print("All executor tests passed!")


if __name__ == "__main__":
    main()
