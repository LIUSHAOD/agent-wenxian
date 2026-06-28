"""MongoDB 单例连接管理器."""

import logging
import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.database import Database
from pymongo.errors import ConnectionFailure, OperationFailure

# 优先加载项目根目录的 .env
_env_loaded = False
if not _env_loaded:
    project_root = Path(__file__).parent.parent
    env_path = project_root / ".env"
    load_dotenv(dotenv_path=str(env_path))
    _env_loaded = True

logger = logging.getLogger(__name__)


class MongoDBClient:
    """MongoDB 单例连接管理器."""

    _instance: Optional["MongoDBClient"] = None
    _client: Optional[MongoClient] = None
    _database_name: str = "deepreview_db"

    def __new__(cls) -> "MongoDBClient":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self) -> None:
        if self._client is not None:
            return

        uri = os.getenv("MONGODB_URI")
        if not uri:
            raise ValueError(
                "MONGODB_URI 环境变量未设置，请检查 .env 文件。"
            )

        try:
            self._client = MongoClient(uri, serverSelectionTimeoutMS=5000)
            # 验证连接
            self._client.admin.command("ping")
            logger.info("MongoDB 连接成功")
        except ConnectionFailure as e:
            logger.error("MongoDB 连接失败: %s", e)
            raise ConnectionFailure(
                f"无法连接到 MongoDB，请检查 URI 和网络: {e}"
            ) from e

    @classmethod
    def get_instance(cls) -> "MongoDBClient":
        """获取 MongoDBClient 单例."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def get_database(self) -> Database:
        """获取 deepreview_db 数据库实例."""
        if self._client is None:
            raise RuntimeError("MongoDB 客户端未初始化")
        return self._client[self._database_name]

    def get_collection(self, name: str) -> Collection:
        """获取指定名称的集合."""
        return self.get_database()[name]

    def close(self) -> None:
        """优雅关闭 MongoDB 连接."""
        if self._client is not None:
            self._client.close()
            self._client = None
            MongoDBClient._instance = None
            logger.info("MongoDB 连接已关闭")

    def ping(self) -> bool:
        """检查 MongoDB 连接健康状态."""
        try:
            if self._client is None:
                return False
            self._client.admin.command("ping")
            return True
        except (ConnectionFailure, OperationFailure):
            return False

    def __del__(self):
        """析构时自动关闭连接."""
        try:
            self.close()
        except Exception:
            # Python 关闭过程中可能无法调用 pymongo，忽略即可
            pass
