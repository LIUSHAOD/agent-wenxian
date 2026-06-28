"""全局配置管理."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """应用配置类."""

    # MongoDB
    mongodb_uri: str

    # DeepSeek API
    deepseek_api_key: str
    deepseek_base_url: str = "https://api.deepseek.com/v1"

    # 百炼 Embedding API (阿里云)
    bailian_api_key: str
    bailian_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    bailian_embedding_model: str = "text-embedding-v3"
    embedding_dimension: int = 1024

    # Semantic Scholar
    semantic_scholar_api_key: str | None = None

    # App
    max_papers_per_search: int = 20
    default_language: str = "zh"
    checkpoint_ttl_days: int = 7

    class Config:
        env_file = str(Path(__file__).parent.parent / ".env")
        env_file_encoding = "utf-8"


@lru_cache
def get_settings() -> Settings:
    """获取配置单例."""
    return Settings()
