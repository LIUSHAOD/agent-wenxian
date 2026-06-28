"""短期记忆实现 - 操作 checkpoints 集合.

用于 LangGraph 状态快照、断点续传。
"""

import json
import logging
import uuid
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from pymongo.errors import PyMongoError

from core.mongodb_client import MongoDBClient

logger = logging.getLogger(__name__)


class ShortTermMemory:
    """短期记忆，基于 MongoDB checkpoints 集合."""

    _COLLECTION_NAME = "checkpoints"

    def __init__(self) -> None:
        self._collection = MongoDBClient.get_instance().get_collection(
            self._COLLECTION_NAME
        )
        self._ensure_indexes()

    def _ensure_indexes(self) -> None:
        """创建必要的索引."""
        try:
            # thread_id 索引，加速查询
            self._collection.create_index(
                [("thread_id", 1)], background=True
            )
            # created_at TTL 索引，7 天后自动清理
            self._collection.create_index(
                [("created_at", 1)],
                expireAfterSeconds=7 * 24 * 3600,
                background=True,
            )
        except PyMongoError as e:
            logger.warning("创建 checkpoints 索引失败: %s", e)

    def _serialize_state(self, state: dict) -> dict:
        """序列化状态，处理 datetime 等不可 JSON 序列化的对象."""
        return json.loads(json.dumps(state, default=str))

    def save_checkpoint(
        self,
        thread_id: str,
        state: dict,
        checkpoint_id: Optional[str] = None,
        checkpoint_ns: str = "default",
        parent_checkpoint_id: Optional[str] = None,
    ) -> str:
        """保存状态检查点.

        Args:
            thread_id: 会话唯一 ID
            state: 状态字典，应包含 messages/current_agent/retrieved_papers/...
            checkpoint_id: 可选，指定检查点 ID，默认生成 UUID
            checkpoint_ns: 命名空间
            parent_checkpoint_id: 父检查点 ID，用于回滚

        Returns:
            检查点 ID
        """
        if checkpoint_id is None:
            checkpoint_id = str(uuid.uuid4())

        doc = {
            "thread_id": thread_id,
            "checkpoint_ns": checkpoint_ns,
            "checkpoint_id": checkpoint_id,
            "state": self._serialize_state(state),
            "created_at": datetime.now(timezone.utc),
            "parent_checkpoint_id": parent_checkpoint_id,
        }

        try:
            self._collection.insert_one(doc)
            logger.debug("保存 checkpoint: thread=%s id=%s", thread_id, checkpoint_id)
        except PyMongoError as e:
            logger.error("保存 checkpoint 失败: %s", e)
            raise

        return checkpoint_id

    def load_checkpoint(
        self, thread_id: str, checkpoint_ns: str = "default"
    ) -> Optional[dict]:
        """加载指定会话最新的检查点.

        Args:
            thread_id: 会话 ID
            checkpoint_ns: 命名空间

        Returns:
            状态字典，如果没有则返回 None
        """
        try:
            doc = self._collection.find_one(
                {"thread_id": thread_id, "checkpoint_ns": checkpoint_ns},
                sort=[("created_at", -1)],
            )
            if doc:
                return doc.get("state")
            return None
        except PyMongoError as e:
            logger.error("加载 checkpoint 失败: %s", e)
            raise

    def list_checkpoints(
        self, thread_id: str, checkpoint_ns: str = "default", limit: int = 50
    ) -> list[dict]:
        """列出指定会话的所有检查点."""
        try:
            cursor = self._collection.find(
                {"thread_id": thread_id, "checkpoint_ns": checkpoint_ns},
                {"state": 0},  # 不返回完整状态，只返回元信息
                sort=[("created_at", -1)],
                limit=limit,
            )
            return list(cursor)
        except PyMongoError as e:
            logger.error("列出 checkpoints 失败: %s", e)
            raise

    def delete_checkpoint(
        self, thread_id: str, checkpoint_id: str, checkpoint_ns: str = "default"
    ) -> bool:
        """删除指定检查点."""
        try:
            result = self._collection.delete_one(
                {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": checkpoint_id,
                }
            )
            return result.deleted_count > 0
        except PyMongoError as e:
            logger.error("删除 checkpoint 失败: %s", e)
            raise

    def delete_old_checkpoints(self, days: int = 7) -> int:
        """删除超过指定天数的检查点.

        注意: TTL 索引会自动处理，此方法用于手动清理。
        """
        cutoff = datetime.now(timezone.utc) - timedelta(days=days)

        try:
            result = self._collection.delete_many({"created_at": {"$lt": cutoff}})
            logger.info("删除 %d 个过期 checkpoints", result.deleted_count)
            return result.deleted_count
        except PyMongoError as e:
            logger.error("删除旧 checkpoints 失败: %s", e)
            raise

    def delete_all_checkpoints(self, thread_id: str) -> int:
        """删除指定会话的所有检查点."""
        try:
            result = self._collection.delete_many({"thread_id": thread_id})
            return result.deleted_count
        except PyMongoError as e:
            logger.error("删除 checkpoints 失败: %s", e)
            raise
