"""向量记忆实现 - 操作 vector_index 集合（本地计算版本）.

不依赖 MongoDB Atlas Vector Search，使用纯 Python 在本地计算余弦相似度。
适合阿里云 MongoDB 等不支持 $vectorSearch 的环境。
"""

import logging
import math
from datetime import datetime, timezone
from typing import Optional

from bson.objectid import ObjectId
from pymongo.errors import PyMongoError

from core.mongodb_client import MongoDBClient

logger = logging.getLogger(__name__)


class VectorMemory:
    """向量记忆，基于 MongoDB vector_index 集合 + 本地相似度计算."""

    _COLLECTION_NAME = "vector_index"

    def __init__(self) -> None:
        self._collection = MongoDBClient.get_instance().get_collection(
            self._COLLECTION_NAME
        )
        self._ensure_indexes()

    def _ensure_indexes(self) -> None:
        """创建基础索引."""
        try:
            self._collection.create_index(
                [("document_id", 1)], background=True
            )
            self._collection.create_index(
                [("metadata.paper_title", 1)], background=True
            )
            self._collection.create_index(
                [("metadata.section", 1)], background=True
            )
            self._collection.create_index(
                [("created_at", 1)], background=True
            )
            # 关键词全文搜索索引
            self._collection.create_index(
                [("text", "text")], background=True
            )
        except PyMongoError as e:
            logger.warning("创建 vector_index 索引失败: %s", e)

    @staticmethod
    def _cosine_similarity(query: list[float], embedding: list[float]) -> float:
        """计算两个向量的余弦相似度."""
        dot = sum(q * e for q, e in zip(query, embedding))
        norm_q = math.sqrt(sum(q * q for q in query))
        norm_e = math.sqrt(sum(e * e for e in embedding))
        if norm_q == 0 or norm_e == 0:
            return 0.0
        return dot / (norm_q * norm_e)

    def add_document(
        self, text: str, embedding: list[float], metadata: Optional[dict] = None
    ) -> str:
        """添加向量文档.

        Args:
            text: 原始文本片段
            embedding: 向量（维度需与模型一致，默认 1024）
            metadata: 元数据

        Returns:
            文档 _id
        """
        doc = {
            "text": text,
            "embedding": embedding,
            "metadata": metadata or {},
            "created_at": datetime.now(timezone.utc),
        }

        try:
            result = self._collection.insert_one(doc)
            logger.debug("添加向量文档: %s", result.inserted_id)
            return str(result.inserted_id)
        except PyMongoError as e:
            logger.error("添加向量文档失败: %s", e)
            raise

    def add_documents(
        self,
        texts: list[str],
        embeddings: list[list[float]],
        metadatas: Optional[list[dict]] = None,
    ) -> list[str]:
        """批量添加向量文档."""
        if len(texts) != len(embeddings):
            raise ValueError("texts 和 embeddings 长度不一致")

        metadatas = metadatas or [{} for _ in texts]
        now = datetime.now(timezone.utc)

        docs = []
        for text, embedding, meta in zip(texts, embeddings, metadatas):
            docs.append(
                {
                    "text": text,
                    "embedding": embedding,
                    "metadata": meta or {},
                    "created_at": now,
                }
            )

        try:
            result = self._collection.insert_many(docs, ordered=False)
            logger.debug("批量添加 %d 个向量文档", len(result.inserted_ids))
            return [str(_id) for _id in result.inserted_ids]
        except PyMongoError as e:
            logger.error("批量添加向量文档失败: %s", e)
            raise

    def search_similar(
        self,
        query_vector: list[float],
        top_k: int = 5,
        filter_dict: Optional[dict] = None,
    ) -> list[dict]:
        """向量相似度搜索（本地计算）.

        从 MongoDB 读取候选文档，在本地计算余弦相似度后排序。
        适合数据量不大的场景（通常 < 10 万条）。

        Args:
            query_vector: 查询向量
            top_k: 返回数量
            filter_dict: 过滤条件，如 {"metadata.paper_title": "..."}

        Returns:
            [{"_id": "", "text": "", "score": float, "metadata": {}}]
        """
        projection = {"text": 1, "metadata": 1, "embedding": 1}

        try:
            cursor = self._collection.find(filter_dict or {}, projection)
        except PyMongoError as e:
            logger.error("查询向量文档失败: %s", e)
            raise

        scored = []
        for doc in cursor:
            embedding = doc.get("embedding")
            if not embedding or len(embedding) != len(query_vector):
                continue

            score = self._cosine_similarity(query_vector, embedding)
            scored.append(
                {
                    "_id": str(doc.get("_id", "")),
                    "text": doc.get("text", ""),
                    "score": score,
                    "metadata": doc.get("metadata", {}),
                }
            )

        scored.sort(key=lambda x: x["score"], reverse=True)
        logger.debug("本地向量搜索返回 %d 条结果", len(scored[:top_k]))
        return scored[:top_k]

    def _keyword_search(
        self, keywords: list[str], top_k: int = 5
    ) -> list[dict]:
        """关键词全文搜索（使用 MongoDB $text 索引）."""
        if not keywords:
            return []

        query = " ".join(keywords)

        try:
            # 先尝试 $text 搜索
            cursor = self._collection.find(
                {"$text": {"$search": query}},
                {
                    "text": 1,
                    "metadata": 1,
                    "score": {"$meta": "textScore"},
                },
            ).sort([("score", {"$meta": "textScore"})]).limit(top_k * 2)

            results = []
            for doc in cursor:
                results.append(
                    {
                        "_id": str(doc.get("_id", "")),
                        "text": doc.get("text", ""),
                        "score": doc.get("score", 0.0),
                        "metadata": doc.get("metadata", {}),
                    }
                )

            if results:
                return results

        except PyMongoError as e:
            logger.warning("$text 搜索失败，尝试正则回退: %s", e)

        # 回退：正则匹配
        return self._keyword_search_regex(keywords, top_k)

    def _keyword_search_regex(
        self, keywords: list[str], top_k: int = 5
    ) -> list[dict]:
        """关键词搜索正则回退方案."""
        try:
            regex_clauses = [
                {"text": {"$regex": kw, "$options": "i"}} for kw in keywords
            ]
            cursor = self._collection.find({"$or": regex_clauses}).limit(top_k * 2)

            results = []
            for doc in cursor:
                results.append(
                    {
                        "_id": str(doc.get("_id", "")),
                        "text": doc.get("text", ""),
                        "score": 1.0,
                        "metadata": doc.get("metadata", {}),
                    }
                )
            return results
        except PyMongoError as e:
            logger.warning("正则关键词搜索失败: %s", e)
            return []

    def hybrid_search(
        self,
        keywords: list[str],
        query_vector: list[float],
        top_k: int = 5,
    ) -> list[dict]:
        """混合搜索：关键词全文搜索 + 向量搜索，合并去重后排序.

        Args:
            keywords: 关键词列表
            query_vector: 查询向量
            top_k: 返回数量

        Returns:
            [{"_id": "", "text": "", "score": float, "metadata": {}}]
        """
        keyword_results = self._keyword_search(keywords, top_k=top_k * 2)
        vector_results = self.search_similar(query_vector, top_k=top_k * 2)

        merged = {}

        if keyword_results:
            max_kw_score = max(r["score"] for r in keyword_results)
            for r in keyword_results:
                doc_id = r["_id"]
                normalized = r["score"] / max_kw_score if max_kw_score > 0 else 0
                merged[doc_id] = {
                    "_id": doc_id,
                    "text": r["text"],
                    "metadata": r["metadata"],
                    "keyword_score": normalized,
                    "vector_score": 0.0,
                }

        if vector_results:
            max_vec_score = max(r["score"] for r in vector_results)
            for r in vector_results:
                doc_id = r["_id"]
                normalized = r["score"] / max_vec_score if max_vec_score > 0 else 0
                if doc_id in merged:
                    merged[doc_id]["vector_score"] = normalized
                else:
                    merged[doc_id] = {
                        "_id": doc_id,
                        "text": r["text"],
                        "metadata": r["metadata"],
                        "keyword_score": 0.0,
                        "vector_score": normalized,
                    }

        for doc in merged.values():
            doc["score"] = 0.3 * doc["keyword_score"] + 0.7 * doc["vector_score"]

        sorted_results = sorted(
            merged.values(), key=lambda x: x["score"], reverse=True
        )[:top_k]

        for doc in sorted_results:
            doc.pop("keyword_score", None)
            doc.pop("vector_score", None)

        logger.debug("混合搜索返回 %d 条结果", len(sorted_results))
        return sorted_results

    def delete_document(self, doc_id: str) -> bool:
        """删除指定向量文档."""
        try:
            result = self._collection.delete_one({"_id": ObjectId(doc_id)})
            return result.deleted_count > 0
        except PyMongoError as e:
            logger.error("删除向量文档失败: %s", e)
            raise

    def delete_by_filter(self, filter_dict: dict) -> int:
        """按条件批量删除向量文档."""
        try:
            result = self._collection.delete_many(filter_dict)
            logger.info("按条件删除 %d 个向量文档", result.deleted_count)
            return result.deleted_count
        except PyMongoError as e:
            logger.error("批量删除向量文档失败: %s", e)
            raise
