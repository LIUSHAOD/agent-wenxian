"""ArXiv API 检索工具."""

import logging
import os
import time
from datetime import datetime, timezone
from typing import Optional
from urllib.parse import quote

import feedparser
import requests
from pymongo import UpdateOne
from pymongo.errors import PyMongoError

from core.mongodb_client import MongoDBClient

logger = logging.getLogger(__name__)


class ArXivSearcher:
    """ArXiv 论文检索器."""

    _BASE_URL = "http://export.arxiv.org/api/query"
    _PDF_BASE_URL = "https://arxiv.org/pdf"
    _COLLECTION_NAME = "papers"
    _REQUEST_DELAY = 1.0  # ArXiv 限流：每秒最多 1 次
    _last_request_time = 0.0

    def __init__(self) -> None:
        self._collection = MongoDBClient.get_instance().get_collection(
            self._COLLECTION_NAME
        )
        self._ensure_indexes()

    def _ensure_indexes(self) -> None:
        """创建 papers 集合索引."""
        try:
            self._collection.create_index(
                [("paper_id", 1)], unique=True, background=True
            )
            self._collection.create_index([("source", 1)], background=True)
            self._collection.create_index([("status", 1)], background=True)
        except PyMongoError as e:
            logger.warning("创建 papers 索引失败: %s", e)

    def _rate_limit(self) -> None:
        """控制请求频率."""
        now = time.time()
        elapsed = now - self._last_request_time
        if elapsed < self._REQUEST_DELAY:
            time.sleep(self._REQUEST_DELAY - elapsed)
        self._last_request_time = time.time()

    def _parse_published_date(self, published_str: str) -> Optional[datetime]:
        """解析 ArXiv 日期字符串."""
        try:
            # ArXiv 格式: 2023-01-15T08:30:00Z
            return datetime.fromisoformat(published_str.replace("Z", "+00:00"))
        except (ValueError, AttributeError):
            return None

    def _entry_to_paper(self, entry: dict) -> dict:
        """将 feedparser entry 转为统一论文格式."""
        arxiv_id = entry.get("id", "").split("/abs/")[-1]
        if not arxiv_id:
            arxiv_id = entry.get("guid", "")

        # 去掉版本号，如 2301.12345v1 → 2301.12345
        paper_id = arxiv_id.split("v")[0]

        pdf_url = ""
        for link in entry.get("links", []):
            if link.get("type") == "application/pdf":
                pdf_url = link.get("href", "")
                break
        if not pdf_url:
            pdf_url = f"{self._PDF_BASE_URL}/{paper_id}.pdf"

        authors = [
            author.get("name", "")
            for author in entry.get("authors", [])
            if author.get("name")
        ]

        published_date = self._parse_published_date(entry.get("published", ""))

        return {
            "paper_id": paper_id,
            "title": entry.get("title", "").replace("\n", " ").strip(),
            "authors": authors,
            "abstract": entry.get("summary", "").replace("\n", " ").strip(),
            "pdf_url": pdf_url,
            "published_date": published_date,
            "source": "arxiv",
            "arxiv_id": arxiv_id,
        }

    def _save_papers(self, papers: list[dict]) -> None:
        """批量保存论文到 papers 集合，去重."""
        if not papers:
            return

        now = datetime.now(timezone.utc)
        ops = []
        for paper in papers:
            paper["retrieved_at"] = now
            paper["status"] = paper.get("status", "retrieved")
            ops.append(
                UpdateOne(
                    {"paper_id": paper["paper_id"]},
                    {"$setOnInsert": paper},
                    upsert=True,
                )
            )

        try:
            self._collection.bulk_write(ops, ordered=False)
            logger.debug("保存 %d 篇 ArXiv 论文到 papers", len(papers))
        except PyMongoError as e:
            logger.warning("保存 ArXiv 论文失败: %s", e)

    def search(
        self,
        query: str,
        max_results: int = 10,
        sort_by: str = "relevance",
        start: int = 0,
    ) -> list[dict]:
        """搜索 ArXiv 论文.

        Args:
            query: 查询字符串，支持 ArXiv 高级语法
            max_results: 最大返回数
            sort_by: 排序方式，可选 relevance/lastUpdatedDate/submittedDate
            start: 分页起始位置

        Returns:
            统一格式的论文列表
        """
        sort_mapping = {
            "relevance": "relevance",
            "lastUpdatedDate": "lastUpdatedDate",
            "submittedDate": "submittedDate",
        }
        sort_param = sort_mapping.get(sort_by, "relevance")

        encoded_query = quote(query)
        url = (
            f"{self._BASE_URL}?search_query={encoded_query}"
            f"&start={start}&max_results={max_results}"
            f"&sortBy={sort_param}&sortOrder=descending"
        )

        self._rate_limit()

        try:
            response = requests.get(url, timeout=30)
            response.raise_for_status()
            data = response.content
        except Exception as e:
            logger.error("ArXiv API 请求失败: %s", e)
            raise RuntimeError(f"ArXiv API 请求失败: {e}") from e

        feed = feedparser.parse(data)
        papers = []
        for entry in feed.entries:
            paper = self._entry_to_paper(entry)
            if paper["paper_id"]:
                papers.append(paper)

        self._save_papers(papers)
        logger.info("ArXiv 检索完成: query=%s, found=%d", query, len(papers))
        return papers

    def get_paper_by_id(self, arxiv_id: str) -> Optional[dict]:
        """根据 ArXiv ID 获取论文详情."""
        # 去掉版本号
        paper_id = arxiv_id.split("v")[0]

        # 先查本地缓存
        try:
            cached = self._collection.find_one({"paper_id": paper_id})
            if cached and cached.get("abstract"):
                logger.debug("ArXiv 论文命中本地缓存: %s", paper_id)
                return cached
        except PyMongoError as e:
            logger.warning("查询本地缓存失败: %s", e)

        # 调 ArXiv API
        papers = self.search(query=f"id:{paper_id}", max_results=1)
        return papers[0] if papers else None

    def download_pdf(self, arxiv_id: str, save_path: str) -> bool:
        """下载 ArXiv PDF.

        Args:
            arxiv_id: ArXiv ID
            save_path: 保存路径

        Returns:
            是否下载成功
        """
        paper_id = arxiv_id.split("v")[0]
        pdf_url = f"{self._PDF_BASE_URL}/{paper_id}.pdf"

        try:
            os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
            response = requests.get(pdf_url, timeout=60)
            response.raise_for_status()
            with open(save_path, "wb") as f:
                f.write(response.content)
            logger.info("下载 PDF 成功: %s -> %s", arxiv_id, save_path)
            return True
        except Exception as e:
            logger.error("下载 PDF 失败: %s", e)
            return False
