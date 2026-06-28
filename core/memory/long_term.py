"""长期记忆实现 - 操作 long_term_memory 集合.

存储论文分析结果、用户偏好、主题知识等长期信息。
"""

import logging
from datetime import datetime, timezone
from typing import Optional

from bson.objectid import ObjectId
from pymongo.errors import PyMongoError

from core.memory.vector_store import VectorMemory
from core.mongodb_client import MongoDBClient

logger = logging.getLogger(__name__)


class LongTermMemory:
    """长期记忆，基于 MongoDB long_term_memory 集合."""

    _COLLECTION_NAME = "long_term_memory"
    _VALID_MEMORY_TYPES = {
        "paper_analysis",
        "user_preference",
        "topic_knowledge",
    }

    def __init__(self) -> None:
        self._collection = MongoDBClient.get_instance().get_collection(
            self._COLLECTION_NAME
        )
        self._vector_memory = VectorMemory()
        self._ensure_indexes()

    def _ensure_indexes(self) -> None:
        """创建长期记忆集合索引."""
        try:
            self._collection.create_index([("topic", 1)], background=True)
            self._collection.create_index([("memory_type", 1)], background=True)
            self._collection.create_index([("tags", 1)], background=True)
            self._collection.create_index(
                [("metadata.created_at", 1)], background=True
            )
            self._collection.create_index(
                [("topic", 1), ("memory_type", 1)], background=True
            )
        except PyMongoError as e:
            logger.warning("创建 long_term_memory 索引失败: %s", e)

    def _validate_memory_type(self, memory_type: str) -> None:
        if memory_type not in self._VALID_MEMORY_TYPES:
            raise ValueError(
                f"非法 memory_type: {memory_type}，必须是 {self._VALID_MEMORY_TYPES}"
            )

    def add_memory(
        self,
        memory_type: str,
        topic: str,
        content: dict,
        tags: Optional[list[str]] = None,
        embedding: Optional[list[float]] = None,
        metadata: Optional[dict] = None,
    ) -> str:
        """添加长期记忆.

        Args:
            memory_type: paper_analysis / user_preference / topic_knowledge
            topic: 研究主题
            content: 具体内容
            tags: 标签列表
            embedding: 可选，向量表示
            metadata: 可选，额外元数据

        Returns:
            记忆 _id
        """
        self._validate_memory_type(memory_type)

        now = datetime.now(timezone.utc)
        base_meta = {
            "created_at": now,
            "last_accessed": now,
            "access_count": 0,
        }
        if metadata:
            base_meta.update(metadata)

        doc = {
            "memory_type": memory_type,
            "topic": topic,
            "content": content,
            "embedding": embedding,
            "metadata": base_meta,
            "tags": tags or [],
        }

        try:
            result = self._collection.insert_one(doc)
            memory_id = str(result.inserted_id)
            logger.debug("添加长期记忆: %s", memory_id)

            # 如果提供了 embedding，同时存入 vector_index
            if embedding:
                text = self._extract_text_for_vector(content)
                vector_meta = {
                    "memory_id": memory_id,
                    "memory_type": memory_type,
                    "topic": topic,
                    "paper_id": base_meta.get("paper_id", ""),
                    "source": base_meta.get("source", ""),
                }
                try:
                    self._vector_memory.add_document(text, embedding, vector_meta)
                except PyMongoError as e:
                    logger.warning("同步写入 vector_index 失败: %s", e)

            return memory_id
        except PyMongoError as e:
            logger.error("添加长期记忆失败: %s", e)
            raise

    def _extract_text_for_vector(self, content: dict) -> str:
        """从 content 中提取用于向量索引的文本."""
        if isinstance(content, str):
            return content[:2000]

        # 尝试拼接关键字段
        parts = []
        for key in ["contribution", "method", "results", "limitations", "key_findings"]:
            value = content.get(key)
            if value:
                if isinstance(value, list):
                    parts.append(f"{key}: " + "; ".join(str(v) for v in value))
                else:
                    parts.append(f"{key}: {value}")

        if parts:
            return "\n".join(parts)[:2000]

        # 兜底：把所有值拼起来
        return str(content)[:2000]

    def query_memories(
        self,
        topic: Optional[str] = None,
        memory_type: Optional[str] = None,
        tags: Optional[list[str]] = None,
        limit: int = 10,
    ) -> list[dict]:
        """查询长期记忆.

        Args:
            topic: 按主题过滤（模糊匹配）
            memory_type: 按类型过滤
            tags: 按标签过滤（任一匹配）
            limit: 返回数量

        Returns:
            记忆文档列表
        """
        query: dict = {}

        if topic:
            query["topic"] = {"$regex": topic, "$options": "i"}
        if memory_type:
            self._validate_memory_type(memory_type)
            query["memory_type"] = memory_type
        if tags:
            query["tags"] = {"$in": tags}

        try:
            cursor = self._collection.find(query).sort(
                [("metadata.last_accessed", -1)]
            ).limit(limit)

            results = []
            for doc in cursor:
                doc["_id"] = str(doc["_id"])
                results.append(doc)
                # 更新访问统计
                self.increment_access_count(doc["_id"])

            return results
        except PyMongoError as e:
            logger.error("查询长期记忆失败: %s", e)
            raise

    def get_memory_by_id(self, memory_id: str) -> Optional[dict]:
        """根据 ID 获取单条记忆."""
        try:
            doc = self._collection.find_one({"_id": ObjectId(memory_id)})
            if doc:
                doc["_id"] = str(doc["_id"])
                self.increment_access_count(memory_id)
                return doc
            return None
        except PyMongoError as e:
            logger.error("获取长期记忆失败: %s", e)
            raise

    def update_memory(self, memory_id: str, content: dict) -> bool:
        """更新记忆内容."""
        try:
            result = self._collection.update_one(
                {"_id": ObjectId(memory_id)},
                {
                    "$set": {
                        "content": content,
                        "metadata.last_accessed": datetime.now(timezone.utc),
                    }
                },
            )
            return result.modified_count > 0
        except PyMongoError as e:
            logger.error("更新长期记忆失败: %s", e)
            raise

    def delete_memory(self, memory_id: str) -> bool:
        """删除记忆，同时删除关联的向量索引."""
        try:
            # 先删除关联的 vector_index 文档
            try:
                self._vector_memory.delete_by_filter({"metadata.memory_id": memory_id})
            except PyMongoError as e:
                logger.warning("删除关联向量索引失败: %s", e)

            result = self._collection.delete_one({"_id": ObjectId(memory_id)})
            return result.deleted_count > 0
        except PyMongoError as e:
            logger.error("删除长期记忆失败: %s", e)
            raise

    def increment_access_count(self, memory_id: str) -> None:
        """增加访问计数并更新最后访问时间."""
        try:
            self._collection.update_one(
                {"_id": ObjectId(memory_id)},
                {
                    "$inc": {"metadata.access_count": 1},
                    "$set": {"metadata.last_accessed": datetime.now(timezone.utc)},
                },
            )
        except PyMongoError as e:
            logger.warning("更新访问计数失败: %s", e)

    def search_by_vector(
        self,
        query_vector: list[float],
        memory_type: Optional[str] = None,
        top_k: int = 5,
    ) -> list[dict]:
        """通过向量相似度搜索相关记忆.

        Args:
            query_vector: 查询向量
            memory_type: 按记忆类型过滤
            top_k: 返回数量

        Returns:
            记忆文档列表
        """
        filter_dict = None
        if memory_type:
            self._validate_memory_type(memory_type)
            filter_dict = {"metadata.memory_type": memory_type}

        try:
            vector_results = self._vector_memory.search_similar(
                query_vector, top_k=top_k, filter_dict=filter_dict
            )
        except PyMongoError as e:
            logger.error("向量搜索记忆失败: %s", e)
            return []

        memory_ids = [r["metadata"].get("memory_id", "") for r in vector_results]
        memory_ids = [m for m in memory_ids if m]

        if not memory_ids:
            return []

        try:
            docs = self._collection.find({"_id": {"$in": [ObjectId(m) for m in memory_ids]}})
            results = []
            for doc in docs:
                doc["_id"] = str(doc["_id"])
                results.append(doc)
                self.increment_access_count(doc["_id"])
            return results
        except PyMongoError as e:
            logger.error("根据向量结果查询记忆失败: %s", e)
            return []
