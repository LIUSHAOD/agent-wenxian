"""Review 任务执行器.

封装 LangGraph 工作流的启动、状态查询、人工反馈提交和结果获取，
供 Streamlit 前端或其他入口调用。
"""

import logging
import uuid
from datetime import datetime, timezone
from typing import Optional

from langgraph.types import Command

from core.mongodb_client import MongoDBClient
from graph.builder import build_graph

logger = logging.getLogger(__name__)


class ReviewExecutor:
    """DeepReview 任务执行器.

    每个任务对应一个 LangGraph thread_id，任务元数据持久化到
    MongoDB 的 review_tasks 集合。
    """

    _COLLECTION_NAME = "review_tasks"

    def __init__(self, graph=None) -> None:
        self.graph = graph or build_graph()
        self._collection = MongoDBClient.get_instance().get_collection(
            self._COLLECTION_NAME
        )

    def _now(self) -> datetime:
        return datetime.now(timezone.utc)

    def _create_task_doc(
        self,
        topic: str,
        config: dict,
        thread_id: str,
    ) -> dict:
        """创建任务文档."""
        task_id = str(uuid.uuid4())
        return {
            "task_id": task_id,
            "topic": topic,
            "status": "pending",
            "config": config,
            "thread_id": thread_id,
            "progress": {
                "total_papers": 0,
                "analyzed_papers": 0,
                "current_stage": "pending",
                "current_agent": "",
                "current_paper_title": "",
            },
            "result": {
                "markdown_content": "",
                "word_count": 0,
                "citation_count": 0,
            },
            "retrieved_papers": [],
            "search_queries": [],
            "strategy": "",
            "sub_topics": [],
            "error_message": None,
            "created_at": self._now(),
            "updated_at": self._now(),
            "completed_at": None,
        }

    def _resolve_stage_from_state(
        self,
        state: dict,
        next_nodes: Optional[tuple] = None,
    ) -> tuple[str, str, str]:
        """根据 LangGraph 状态和下一个节点解析当前阶段、当前 Agent 与状态.

        如果图停在人工确认节点前，把 progress.current_stage 覆盖为等待阶段。
        """
        waiting_stage_map = {
            "human_confirm_strategy": "waiting_for_strategy_confirmation",
            "human_confirm_papers": "waiting_for_papers_confirmation",
            "human_confirm_analysis": "waiting_for_analysis_confirmation",
            "human_confirm_draft": "waiting_for_draft_confirmation",
        }

        progress = state.get("progress", {})
        current_stage = progress.get("current_stage", "")
        current_agent = progress.get("current_agent", "")

        if next_nodes:
            next_node = next_nodes[0]
            if next_node in waiting_stage_map:
                current_stage = waiting_stage_map[next_node]
                current_agent = "human"

        status_map = {
            "routing": "pending",
            "retrieving": "retrieving",
            "analyzing": "analyzing",
            "synthesizing": "synthesizing",
            "waiting_for_strategy_confirmation": "reviewing",
            "waiting_for_papers_confirmation": "reviewing",
            "waiting_for_analysis_confirmation": "reviewing",
            "waiting_for_draft_confirmation": "reviewing",
            "completed": "completed",
        }
        status = status_map.get(current_stage, "pending")

        if state.get("error_message"):
            status = "failed"

        return current_stage, current_agent, status

    def _update_task(
        self,
        task_id: str,
        state: dict,
        next_nodes: Optional[tuple] = None,
    ) -> None:
        """根据 LangGraph 状态更新任务记录."""
        logger.info(
            "_update_task 输入状态键: %s, retrieved_papers 数量: %d",
            list(state.keys()),
            len(state.get("retrieved_papers", [])),
        )
        progress = state.get("progress", {})
        current_stage, current_agent, status = self._resolve_stage_from_state(
            state, next_nodes
        )

        update_doc = {
            "$set": {
                "status": status,
                "progress": {
                    "total_papers": progress.get("total_papers", 0),
                    "analyzed_papers": progress.get("analyzed_papers", 0),
                    "current_stage": current_stage,
                    "current_agent": current_agent,
                    "current_paper_title": state.get("current_paper_title", ""),
                },
                "result.markdown_content": state.get("final_markdown", ""),
                "result.citations": state.get("citations", []),
                "result.word_count": len(state.get("final_markdown", "")),
                "result.citation_count": len(state.get("citations", [])),
                "retrieved_papers": state.get("retrieved_papers", []),
                "search_queries": state.get("search_queries", []),
                "strategy": state.get("strategy", ""),
                "sub_topics": state.get("sub_topics", []),
                "error_message": state.get("error_message"),
                "updated_at": self._now(),
            }
        }

        if status in {"completed", "failed"}:
            update_doc["$set"]["completed_at"] = self._now()

        try:
            self._collection.update_one({"task_id": task_id}, update_doc)
            logger.info(
                "任务 %s 已更新: status=%s, current_stage=%s, retrieved_papers=%d",
                task_id,
                status,
                current_stage,
                len(state.get("retrieved_papers", [])),
            )
        except Exception as e:
            logger.error("更新任务 %s 失败: %s", task_id, e)

    def start_task(self, topic: str, config: Optional[dict] = None) -> str:
        """创建新任务并启动工作流.

        Args:
            topic: 研究主题
            config: 用户配置，如 {"style": "academic", "max_papers": 20}

        Returns:
            task_id
        """
        logger.info("start_task 被调用: topic=%s", topic[:50])
        if not topic or not topic.strip():
            raise ValueError("主题不能为空")

        config = config or {}
        thread_id = str(uuid.uuid4())
        task_doc = self._create_task_doc(topic, config, thread_id)
        task_id = task_doc["task_id"]

        try:
            self._collection.insert_one(task_doc)
        except Exception as e:
            logger.error("创建任务失败: %s", e)
            raise

        initial_state = {
            "topic": topic.strip(),
            "task_id": task_id,
            "config": config,
            "current_paper_index": 0,
            "progress": {
                "total_papers": 0,
                "analyzed_papers": 0,
                "current_stage": "pending",
            },
        }

        try:
            self.graph.invoke(
                initial_state,
                {"configurable": {"thread_id": thread_id}},
            )
            graph_state = self.graph.get_state(
                {"configurable": {"thread_id": thread_id}}
            )
            self._update_task(
                task_id,
                graph_state.values if graph_state else {},
                graph_state.next if graph_state else None,
            )
        except Exception as e:
            logger.error("启动任务 %s 失败: %s", task_id, e)
            self._collection.update_one(
                {"task_id": task_id},
                {
                    "$set": {
                        "status": "failed",
                        "error_message": f"启动失败: {e}",
                        "updated_at": self._now(),
                    }
                },
            )
            raise

        return task_id

    def submit_human_feedback(
        self,
        task_id: str,
        feedback: str,
    ) -> dict:
        """提交人工反馈，继续执行工作流.

        Args:
            task_id: 任务 ID
            feedback: 用户反馈文本

        Returns:
            执行后的状态字典
        """
        task = self._get_task_doc(task_id)
        if not task:
            raise ValueError(f"任务不存在: {task_id}")

        logger.info("submit_human_feedback 被调用: task_id=%s", task_id)
        thread_id = task["thread_id"]
        config = {"configurable": {"thread_id": thread_id}}

        try:
            self.graph.invoke(
                Command(resume=feedback),
                config,
            )
            graph_state = self.graph.get_state(config)
            self._update_task(
                task_id,
                graph_state.values if graph_state else {},
                graph_state.next if graph_state else None,
            )
            return graph_state.values if graph_state else {}
        except Exception as e:
            logger.error("提交反馈 %s 失败: %s", task_id, e)
            self._collection.update_one(
                {"task_id": task_id},
                {
                    "$set": {
                        "status": "failed",
                        "error_message": f"反馈处理失败: {e}",
                        "updated_at": self._now(),
                    }
                },
            )
            raise

    def get_task_status(self, task_id: str) -> Optional[dict]:
        """获取任务当前状态.

        优先返回 MongoDB 中的任务记录，便于前端快速查询。
        仅在任务处于运行中阶段时才同步 LangGraph 状态，减少不必要的查询与写入。
        """
        logger.debug("get_task_status 被调用: task_id=%s", task_id)
        task = self._get_task_doc(task_id)
        if not task:
            return None

        # 仅在运行中阶段同步图状态，等待阶段状态不会自动变化
        active_stages = {
            "routing",
            "retrieving",
            "analyzing",
            "synthesizing",
        }
        current_stage = task.get("progress", {}).get("current_stage", "")
        if (
            current_stage in active_stages
            and task.get("status") not in {"completed", "failed"}
        ):
            try:
                graph_state = self.graph.get_state(
                    {"configurable": {"thread_id": task["thread_id"]}}
                )
                logger.info(
                    "get_task_status 同步图状态: task_id=%s, next=%s, keys=%s",
                    task_id,
                    graph_state.next if graph_state else None,
                    list(graph_state.values.keys())
                    if graph_state and graph_state.values
                    else [],
                )
                if graph_state and graph_state.values:
                    self._update_task(
                        task_id,
                        graph_state.values,
                        graph_state.next if graph_state else None,
                    )
                    task = self._get_task_doc(task_id)
            except Exception as e:
                logger.warning("同步任务 %s 状态失败: %s", task_id, e)

        return self._serialize_task(task)
    def get_task_result(self, task_id: str) -> Optional[dict]:
        """获取任务最终结果."""
        task = self._get_task_doc(task_id)
        if not task:
            return None
        return {
            "task_id": task["task_id"],
            "topic": task["topic"],
            "status": task["status"],
            "final_markdown": task.get("result", {}).get("markdown_content", ""),
            "citations": task.get("result", {}).get("citations", []),
            "word_count": task.get("result", {}).get("word_count", 0),
            "citation_count": task.get("result", {}).get("citation_count", 0),
            "error_message": task.get("error_message"),
            "completed_at": task.get("completed_at"),
        }

    def list_tasks(self, limit: int = 10) -> list[dict]:
        """列出最近任务."""
        try:
            cursor = (
                self._collection.find()
                .sort("created_at", -1)
                .limit(limit)
            )
            return [self._serialize_task(doc) for doc in cursor]
        except Exception as e:
            logger.error("列出任务失败: %s", e)
            return []

    def _get_task_doc(self, task_id: str) -> Optional[dict]:
        """获取原始任务文档."""
        try:
            return self._collection.find_one({"task_id": task_id})
        except Exception as e:
            logger.error("查询任务 %s 失败: %s", task_id, e)
            return None

    @staticmethod
    def _serialize_task(doc: dict) -> dict:
        """序列化任务文档，处理 ObjectId 和 datetime."""

        def _convert(value):
            if isinstance(value, dict):
                return {k: _convert(v) for k, v in value.items()}
            if isinstance(value, list):
                return [_convert(v) for v in value]
            if hasattr(value, "isoformat"):
                return value.isoformat()
            return value

        result = _convert(doc)
        if "_id" in result:
            result["_id"] = str(result["_id"])
        return result
