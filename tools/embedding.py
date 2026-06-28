"""Embedding 客户端 - 支持百炼(Bailian) API.

缓存层使用 MongoDB 存储，避免重复调用百炼 API。
"""

import hashlib
import logging
from datetime import datetime, timezone
from typing import List, Optional

import requests
from pymongo.errors import PyMongoError

from config.settings import get_settings
from core.mongodb_client import MongoDBClient

logger = logging.getLogger(__name__)


def _make_cache_key(text: str) -> str:
    """生成文本的 MD5 缓存键."""
    return hashlib.md5(text[:8000].encode("utf-8")).hexdigest()


class EmbeddingClient:
    """Embedding 客户端，封装百炼 API 调用."""

    def __init__(self) -> None:
        settings = get_settings()
        self.api_key = settings.bailian_api_key
        self.base_url = settings.bailian_base_url.rstrip("/")
        self.model = settings.bailian_embedding_model
        self.dimension = settings.embedding_dimension
        self.timeout = 30

    def _call_api(self, texts: List[str]) -> List[List[float]]:
        """调用百炼 Embedding API.

        百炼 API 兼容 OpenAI 格式:
        POST /v1/embeddings
        Authorization: Bearer {api_key}
        {"model": "text-embedding-v3", "input": ["text1", "text2"]}
        """
        url = f"{self.base_url}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "input": texts,
        }

        try:
            response = requests.post(
                url, headers=headers, json=payload, timeout=self.timeout
            )
            response.raise_for_status()
            data = response.json()

            if "data" not in data:
                raise RuntimeError(f"API 返回异常: {data}")

            # 按 index 排序，保证顺序与输入一致
            embeddings = sorted(data["data"], key=lambda x: x["index"])
            return [item["embedding"] for item in embeddings]

        except requests.HTTPError as e:
            logger.error(
                "百炼 API HTTP 错误: %s, 响应: %s",
                e,
                e.response.text if e.response else "",
            )
            raise RuntimeError(f"Embedding API 调用失败: {e}") from e
        except requests.RequestException as e:
            logger.error("百炼 API 请求异常: %s", e)
            raise RuntimeError(f"Embedding API 请求失败: {e}") from e

    def embed_text(self, text: str) -> List[float]:
        """对单条文本生成 Embedding 向量.

        Args:
            text: 输入文本

        Returns:
            向量列表 (维度由模型决定，text-embedding-v3 默认 1024)
        """
        if not text or not text.strip():
            logger.warning("输入文本为空，返回零向量")
            return [0.0] * self.dimension

        # 文本截断: 百炼 text-embedding-v3 支持最长 8192 tokens
        # 按字符数粗略截断 (中文 1 字符 ≈ 1 token，英文 1 单词 ≈ 1.3 tokens)
        max_chars = 8000
        if len(text) > max_chars:
            text = text[:max_chars]
            logger.debug("文本超过 %d 字符，已截断", max_chars)

        results = self._call_api([text])
        return results[0]

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """批量生成 Embedding 向量.

        Args:
            texts: 文本列表

        Returns:
            向量列表的列表
        """
        if not texts:
            return []

        # 过滤空文本
        valid_texts = []
        empty_indices = []
        for i, t in enumerate(texts):
            if t and t.strip():
                valid_texts.append(t[:8000])
            else:
                empty_indices.append(i)

        if not valid_texts:
            return [[0.0] * self.dimension for _ in texts]

        # 百炼批量上限约 25 条，分批调用
        batch_size = 25
        all_embeddings = []
        for i in range(0, len(valid_texts), batch_size):
            batch = valid_texts[i : i + batch_size]
            batch_results = self._call_api(batch)
            all_embeddings.extend(batch_results)

        # 将空文本位置插回零向量
        # 从后往前插入，避免前面插入导致后续索引偏移
        for idx in reversed(empty_indices):
            all_embeddings.insert(idx, [0.0] * self.dimension)

        return all_embeddings


class CachedEmbeddingClient(EmbeddingClient):
    """带 MongoDB 缓存的 Embedding 客户端.

    将已生成的 embedding 存入 MongoDB 的 embedding_cache 集合，
    下次遇到相同文本时直接返回缓存结果，减少 API 调用次数。
    """

    _CACHE_TTL_DAYS = 30
    _CACHE_COLLECTION_NAME = "embedding_cache"

    def __init__(self) -> None:
        super().__init__()
        try:
            self._collection = MongoDBClient.get_instance().get_collection(
                self._CACHE_COLLECTION_NAME
            )
            self._ensure_indexes()
            self._cache_enabled = True
        except PyMongoError as e:
            logger.warning("MongoDB 缓存初始化失败，将使用无缓存模式: %s", e)
            self._collection = None
            self._cache_enabled = False

    def _ensure_indexes(self) -> None:
        """创建缓存集合索引."""
        if self._collection is None:
            return
        try:
            # 按 text_hash 唯一索引，用于快速查找
            self._collection.create_index(
                [("text_hash", 1)], unique=True, background=True
            )
            # 按 model 索引，方便按模型清理
            self._collection.create_index([("model", 1)], background=True)
            # TTL 索引：30 天后自动清理过期缓存
            self._collection.create_index(
                [("created_at", 1)],
                expireAfterSeconds=self._CACHE_TTL_DAYS * 24 * 3600,
                background=True,
            )
        except PyMongoError as e:
            logger.warning("创建 embedding_cache 索引失败: %s", e)

    def _find_in_cache(self, text_hash: str) -> Optional[List[float]]:
        """从 MongoDB 查询缓存."""
        if not self._cache_enabled or self._collection is None:
            return None
        try:
            doc = self._collection.find_one(
                {"text_hash": text_hash, "model": self.model},
                {"embedding": 1},
            )
            if doc and "embedding" in doc:
                logger.debug("MongoDB embedding 缓存命中: %s", text_hash)
                return doc["embedding"]
        except PyMongoError as e:
            logger.warning("查询 embedding 缓存失败: %s", e)
        return None

    def _save_to_cache(self, text: str, embedding: List[float]) -> None:
        """将单个 embedding 写入 MongoDB 缓存."""
        if not self._cache_enabled or self._collection is None:
            return
        try:
            text_hash = _make_cache_key(text)
            self._collection.update_one(
                {"text_hash": text_hash},
                {
                    "$set": {
                        "text_hash": text_hash,
                        "text_preview": text[:200],
                        "embedding": embedding,
                        "model": self.model,
                        "dimension": self.dimension,
                        "created_at": datetime.now(timezone.utc),
                    }
                },
                upsert=True,
            )
        except PyMongoError as e:
            logger.warning("写入 embedding 缓存失败: %s", e)

    def _save_many_to_cache(
        self, texts: List[str], embeddings: List[List[float]]
    ) -> None:
        """将多个 embedding 批量写入 MongoDB 缓存."""
        if not self._cache_enabled or self._collection is None:
            return
        if not texts or not embeddings or len(texts) != len(embeddings):
            return

        now = datetime.now(timezone.utc)
        ops = []
        for text, embedding in zip(texts, embeddings):
            if not text or not text.strip():
                continue
            text_hash = _make_cache_key(text)
            ops.append(
                {
                    "updateOne": {
                        "filter": {"text_hash": text_hash},
                        "update": {
                            "$set": {
                                "text_hash": text_hash,
                                "text_preview": text[:200],
                                "embedding": embedding,
                                "model": self.model,
                                "dimension": self.dimension,
                                "created_at": now,
                            }
                        },
                        "upsert": True,
                    }
                }
            )

        if not ops:
            return

        try:
            self._collection.bulk_write(ops, ordered=False)
        except PyMongoError as e:
            logger.warning("批量写入 embedding 缓存失败: %s", e)

    def embed_text(self, text: str) -> List[float]:
        """嵌入单条文本，优先从 MongoDB 缓存读取."""
        if not text or not text.strip():
            return [0.0] * self.dimension

        max_chars = 8000
        if len(text) > max_chars:
            text = text[:max_chars]

        text_hash = _make_cache_key(text)
        cached = self._find_in_cache(text_hash)
        if cached is not None:
            return cached

        result = super().embed_text(text)
        self._save_to_cache(text, result)
        return result

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """批量嵌入，优先从 MongoDB 缓存读取."""
        if not texts:
            return []

        # 截断并收集有效文本
        valid_texts = []
        valid_indices = []
        empty_indices = []
        for i, raw_text in enumerate(texts):
            if raw_text and raw_text.strip():
                text = raw_text[:8000]
                valid_texts.append(text)
                valid_indices.append(i)
            else:
                empty_indices.append(i)

        if not valid_texts:
            return [[0.0] * self.dimension for _ in texts]

        # 查询缓存
        results = [None] * len(texts)
        missed_texts = []
        missed_positions = []

        for pos, text in zip(valid_indices, valid_texts):
            text_hash = _make_cache_key(text)
            cached = self._find_in_cache(text_hash)
            if cached is not None:
                results[pos] = cached
            else:
                missed_texts.append(text)
                missed_positions.append(pos)

        # 调用 API 获取未命中的 embedding
        if missed_texts:
            missed_embeddings = super().embed_batch(missed_texts)
            self._save_many_to_cache(missed_texts, missed_embeddings)
            for pos, emb in zip(missed_positions, missed_embeddings):
                results[pos] = emb

        # 空文本补零向量
        for idx in empty_indices:
            results[idx] = [0.0] * self.dimension

        return results


def get_embedding_client() -> CachedEmbeddingClient:
    """获取带 MongoDB 缓存的 Embedding 客户端单例."""
    return CachedEmbeddingClient()
