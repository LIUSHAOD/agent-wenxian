"""MongoDB Checkpoint 持久化.

把 LangGraph 的运行状态持久化到 MongoDB，避免 Streamlit 重启后状态丢失。
"""

import logging
from collections.abc import Iterator, Sequence
from datetime import datetime, timezone
from typing import Any, Optional

from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    RunnableConfig,
)
from pymongo import ASCENDING
from pymongo.errors import PyMongoError

from core.mongodb_client import MongoDBClient

logger = logging.getLogger(__name__)


class MongoDBCheckpointSaver(BaseCheckpointSaver):
    """基于 MongoDB 的 LangGraph Checkpoint 存储.

    最小实现，仅支持单线程 checkpoint 的读写，满足中断/恢复需求。
    """

    _COLLECTION_NAME = "langgraph_checkpoints"

    def __init__(self) -> None:
        super().__init__()
        self._collection = MongoDBClient.get_instance().get_collection(
            self._COLLECTION_NAME
        )
        self._ensure_indexes()

    def _ensure_indexes(self) -> None:
        """创建索引."""
        try:
            self._collection.create_index(
                [("thread_id", ASCENDING), ("checkpoint_id", ASCENDING)],
                unique=True,
                background=True,
            )
        except PyMongoError as e:
            logger.warning("创建 checkpoint 索引失败: %s", e)

    @staticmethod
    def _config_to_thread_id(config: RunnableConfig) -> str:
        """从 config 中提取 thread_id."""
        return str(config.get("configurable", {}).get("thread_id", ""))

    def get_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        """获取指定 thread 的最新 checkpoint."""
        thread_id = self._config_to_thread_id(config)
        if not thread_id:
            return None

        try:
            doc = self._collection.find_one(
                {"thread_id": thread_id},
                sort=[("created_at", -1)],
            )
        except PyMongoError as e:
            logger.error("读取 checkpoint 失败: %s", e)
            return None

        if not doc:
            return None

        checkpoint = self.serde.loads_typed(
            (doc["checkpoint_type"], doc["checkpoint"])
        )
        metadata = (
            self.serde.loads_typed((doc["metadata_type"], doc["metadata"]))
            if doc.get("metadata")
            else {}
        )
        return CheckpointTuple(
            config=config,
            checkpoint=checkpoint,
            metadata=metadata,
            parent_config=None,
            pending_writes=None,
        )

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: Any,
    ) -> RunnableConfig:
        """保存 checkpoint."""
        thread_id = self._config_to_thread_id(config)
        if not thread_id:
            logger.warning("保存 checkpoint 时缺少 thread_id")
            return config

        checkpoint_type, checkpoint_bytes = self.serde.dumps_typed(checkpoint)
        metadata_type, metadata_bytes = self.serde.dumps_typed(metadata)

        try:
            self._collection.insert_one(
                {
                    "thread_id": thread_id,
                    "checkpoint_id": checkpoint.get("id", ""),
                    "checkpoint_type": checkpoint_type,
                    "checkpoint": checkpoint_bytes,
                    "metadata_type": metadata_type,
                    "metadata": metadata_bytes,
                    "created_at": datetime.now(timezone.utc),
                }
            )
        except PyMongoError as e:
            logger.error("保存 checkpoint 失败: %s", e)

        return config

    def list(
        self,
        config: Optional[RunnableConfig],
        *,
        filter: Optional[dict[str, Any]] = None,
        before: Optional[RunnableConfig] = None,
        limit: Optional[int] = None,
    ) -> Iterator[CheckpointTuple]:
        """列出 checkpoint（最小实现）."""
        thread_id = self._config_to_thread_id(config) if config else ""
        query: dict[str, Any] = {}
        if thread_id:
            query["thread_id"] = thread_id

        try:
            cursor = self._collection.find(query).sort("created_at", -1)
            if limit:
                cursor = cursor.limit(limit)

            for doc in cursor:
                checkpoint = self.serde.loads_typed(
                    (doc["checkpoint_type"], doc["checkpoint"])
                )
                metadata = (
                    self.serde.loads_typed((doc["metadata_type"], doc["metadata"]))
                    if doc.get("metadata")
                    else {}
                )
                yield CheckpointTuple(
                    config=config
                    or {"configurable": {"thread_id": doc["thread_id"]}},
                    checkpoint=checkpoint,
                    metadata=metadata,
                    parent_config=None,
                    pending_writes=None,
                )
        except PyMongoError as e:
            logger.error("列出 checkpoint 失败: %s", e)
            return iter([])

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        """保存中间 writes（最小实现，暂不做增量写入）."""
        # 最小实现：writes 会在下一步 checkpoint 时通过 channel_values 保存
        pass

    def delete_thread(self, thread_id: str) -> None:
        """删除指定 thread 的所有 checkpoint."""
        try:
            self._collection.delete_many({"thread_id": thread_id})
        except PyMongoError as e:
            logger.error("删除 checkpoint 失败: %s", e)
