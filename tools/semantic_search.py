"""Semantic Scholar API 检索工具."""

import logging
import time
from datetime import datetime, timezone
from typing import Optional

import requests
from pymongo import UpdateOne
from pymongo.errors import PyMongoError

from config.settings import get_settings
from core.mongodb_client import MongoDBClient

logger = logging.getLogger(__name__)


class SemanticSearcher:
    """Semantic Scholar 论文检索器."""

    _BASE_URL = "https://api.semanticscholar.org/graph/v1"
    _COLLECTION_NAME = "papers"
    _REQUEST_DELAY_NO_KEY = 5.0  # 无 API key 时，每秒最多 1 次（官方建议 5 秒）
    _MAX_RETRIES = 3
    _last_request_time = 0.0
    _DEFAULT_FIELDS = [
        "paperId",
        "title",
        "abstract",
        "authors",
        "year",
        "citationCount",
        "openAccessPdf",
        "venue",
        "publicationDate",
        "externalIds",
    ]

    def __init__(self) -> None:
        settings = get_settings()
        self.api_key = settings.semantic_scholar_api_key
        self.headers = {
            "Accept": "application/json",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        }
        if self.api_key:
            self.headers["x-api-key"] = self.api_key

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
        if self.api_key:
            return
        now = time.time()
        elapsed = now - self._last_request_time
        if elapsed < self._REQUEST_DELAY_NO_KEY:
            time.sleep(self._REQUEST_DELAY_NO_KEY - elapsed)
        self._last_request_time = time.time()

    def _make_request(self, url: str, params: Optional[dict] = None) -> dict:
        """发送 GET 请求，带重试机制."""
        self._rate_limit()

        last_error = None
        for attempt in range(self._MAX_RETRIES):
            try:
                response = requests.get(
                    url, headers=self.headers, params=params, timeout=30
                )

                # 对 403/429/5xx 重试
                if response.status_code in (403, 429, 502, 503, 504):
                    wait = 2 * (attempt + 1)
                    last_error = RuntimeError(
                        f"HTTP {response.status_code}: {response.text[:200]}"
                    )
                    logger.warning(
                        "Semantic Scholar %d，%d 秒后重试 (%d/%d)",
                        response.status_code,
                        wait,
                        attempt + 1,
                        self._MAX_RETRIES,
                    )
                    time.sleep(wait)
                    continue

                response.raise_for_status()
                return response.json()

            except requests.HTTPError as e:
                last_error = e
                logger.error("Semantic Scholar HTTP 错误: %s", e)
                if attempt < self._MAX_RETRIES - 1:
                    time.sleep(2 * (attempt + 1))
            except requests.RequestException as e:
                last_error = e
                logger.error("Semantic Scholar 请求异常: %s", e)
                if attempt < self._MAX_RETRIES - 1:
                    time.sleep(2 * (attempt + 1))

        raise RuntimeError(f"Semantic Scholar API 失败: {last_error}") from last_error

    def _paper_to_uniform(self, paper: dict) -> dict:
        """将 Semantic Scholar 结果转为统一论文格式."""
        paper_id = paper.get("paperId", "")

        authors = []
        for author in paper.get("authors", []):
            name = author.get("name") if isinstance(author, dict) else str(author)
            if name:
                authors.append(name)

        # 获取 PDF URL
        pdf_url = ""
        oa_pdf = paper.get("openAccessPdf")
        if isinstance(oa_pdf, dict):
            pdf_url = oa_pdf.get("url", "")

        # 获取 arXiv ID（如果有）
        external_ids = paper.get("externalIds", {}) or {}
        arxiv_id = external_ids.get("ArXiv", "")
        if arxiv_id and not pdf_url:
            pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"

        # 解析出版日期
        published_date = None
        pub_date_str = paper.get("publicationDate")
        if pub_date_str:
            try:
                published_date = datetime.fromisoformat(pub_date_str)
            except ValueError:
                pass

        year = paper.get("year")
        if year and not published_date:
            try:
                published_date = datetime(year, 1, 1, tzinfo=timezone.utc)
            except (TypeError, ValueError):
                pass

        return {
            "paper_id": paper_id,
            "title": paper.get("title", ""),
            "authors": authors,
            "abstract": paper.get("abstract", "") or "",
            "pdf_url": pdf_url,
            "published_date": published_date,
            "source": "semantic_scholar",
            "citation_count": paper.get("citationCount", 0) or 0,
            "influential_citation_count": paper.get("influentialCitationCount", 0) or 0,
            "venue": paper.get("venue", ""),
            "year": year,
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
            logger.debug("保存 %d 篇 Semantic Scholar 论文到 papers", len(papers))
        except PyMongoError as e:
            logger.warning("保存 Semantic Scholar 论文失败: %s", e)

    def search(
        self,
        query: str,
        max_results: int = 10,
        fields: Optional[list[str]] = None,
    ) -> list[dict]:
        """搜索 Semantic Scholar 论文.

        Args:
            query: 查询字符串
            max_results: 最大返回数
            fields: 返回字段列表

        Returns:
            统一格式的论文列表
        """
        fields = fields or self._DEFAULT_FIELDS
        url = f"{self._BASE_URL}/paper/search"
        params = {
            "query": query,
            "limit": max_results,
            "fields": ",".join(fields),
        }

        data = self._make_request(url, params)
        papers_raw = data.get("data", [])

        papers = []
        for paper in papers_raw:
            uniform = self._paper_to_uniform(paper)
            if uniform["paper_id"]:
                papers.append(uniform)

        self._save_papers(papers)
        logger.info(
            "Semantic Scholar 检索完成: query=%s, found=%d", query, len(papers)
        )
        return papers

    def get_paper_details(
        self, paper_id: str, fields: Optional[list[str]] = None
    ) -> Optional[dict]:
        """获取单篇论文详情."""
        # 先查本地缓存
        try:
            cached = self._collection.find_one({"paper_id": paper_id})
            if cached and cached.get("abstract"):
                logger.debug("Semantic Scholar 论文命中本地缓存: %s", paper_id)
                return cached
        except PyMongoError as e:
            logger.warning("查询本地缓存失败: %s", e)

        fields = fields or self._DEFAULT_FIELDS
        url = f"{self._BASE_URL}/paper/{paper_id}"
        params = {"fields": ",".join(fields)}

        try:
            data = self._make_request(url, params)
            return self._paper_to_uniform(data)
        except RuntimeError as e:
            logger.error("获取论文详情失败: %s", e)
            return None

    def get_paper_citations(self, paper_id: str, limit: int = 100) -> list[dict]:
        """获取论文的被引用列表."""
        url = f"{self._BASE_URL}/paper/{paper_id}/citations"
        params = {
            "limit": limit,
            "fields": "paperId,title,abstract,authors,year,citationCount",
        }

        data = self._make_request(url, params)
        papers_raw = data.get("data", [])

        papers = []
        for item in papers_raw:
            citing_paper = item.get("citingPaper", {})
            uniform = self._paper_to_uniform(citing_paper)
            if uniform["paper_id"]:
                papers.append(uniform)

        return papers
