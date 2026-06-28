"""检索 Agent - 执行论文检索."""

import logging
from typing import Optional, Tuple

from config.settings import get_settings
from core.memory.vector_store import VectorMemory
from core.mongodb_client import MongoDBClient
from tools.arxiv_search import ArXivSearcher
from tools.embedding import get_embedding_client
from tools.semantic_search import SemanticSearcher

logger = logging.getLogger(__name__)


class RetrieverAgent:
    """检索 Agent，根据策略获取论文列表."""

    def __init__(
        self,
        arxiv_searcher: Optional[ArXivSearcher] = None,
        semantic_searcher: Optional[SemanticSearcher] = None,
        vector_memory: Optional[VectorMemory] = None,
    ) -> None:
        self.arxiv = arxiv_searcher or ArXivSearcher()
        self.semantic = semantic_searcher
        self.vector_memory = vector_memory or VectorMemory()
        self.embedding_client = get_embedding_client()
        self.settings = get_settings()

    def _get_semantic_searcher(self) -> Optional[SemanticSearcher]:
        """获取 Semantic Scholar 搜索器，如果未配置有效 API Key 或初始化失败则返回 None."""
        api_key = self.settings.semantic_scholar_api_key
        if not api_key or api_key.lower() in {"", "optional_key", "your_key", "none"}:
            logger.debug("未配置有效 Semantic Scholar API Key，跳过该数据源")
            return None

        if self.semantic is not None:
            return self.semantic
        try:
            self.semantic = SemanticSearcher()
            return self.semantic
        except Exception as e:
            logger.warning("Semantic Scholar 初始化失败，将仅使用 ArXiv: %s", e)
            return None

    def _search_keyword(
        self, sub_topics: list[str], max_papers: int
    ) -> Tuple[list[dict], list[str]]:
        """关键词搜索：对每个子主题搜索 ArXiv + Semantic Scholar."""
        all_papers = []
        queries = []

        for sub_topic in sub_topics:
            # ArXiv 搜索
            arxiv_query = sub_topic.replace(" ", " AND ")
            try:
                arxiv_papers = self.arxiv.search(
                    query=arxiv_query, max_results=max(10, max_papers // len(sub_topics))
                )
                all_papers.extend(arxiv_papers)
                queries.append(f"arxiv: {arxiv_query}")
            except Exception as e:
                logger.warning("ArXiv 搜索失败 [%s]: %s", sub_topic, e)

            # Semantic Scholar 搜索
            semantic = self._get_semantic_searcher()
            if semantic:
                try:
                    semantic_papers = semantic.search(
                        query=sub_topic,
                        max_results=max(10, max_papers // len(sub_topics)),
                    )
                    all_papers.extend(semantic_papers)
                    queries.append(f"semantic: {sub_topic}")
                except Exception as e:
                    logger.warning("Semantic Scholar 搜索失败 [%s]: %s", sub_topic, e)

        return all_papers, queries

    def _search_vector(
        self, sub_topics: list[str], top_k: int
    ) -> Tuple[list[dict], list[str]]:
        """向量搜索：将子主题嵌入后在 vector_index 中检索."""
        all_results = []
        queries = []

        for sub_topic in sub_topics:
            try:
                query_vector = self.embedding_client.embed_text(sub_topic)
                results = self.vector_memory.search_similar(
                    query_vector=query_vector,
                    top_k=max(5, top_k // len(sub_topics)),
                )
                all_results.extend(results)
                queries.append(f"vector: {sub_topic}")
            except Exception as e:
                logger.warning("向量搜索失败 [%s]: %s", sub_topic, e)

        # vector_index 里存的是文本片段，需要转换成论文格式
        papers = self._vector_results_to_papers(all_results)
        return papers, queries

    def _vector_results_to_papers(self, results: list[dict]) -> list[dict]:
        """将 vector_index 搜索结果转换为统一论文格式."""
        papers = []
        seen = set()

        for r in results:
            meta = r.get("metadata", {})
            paper_id = meta.get("paper_id", "") or meta.get("memory_id", "")
            title = meta.get("paper_title", "") or meta.get("topic", "") or "未知论文"

            if not paper_id:
                paper_id = f"vec_{hash(title) % 100000}"

            if paper_id in seen:
                continue
            seen.add(paper_id)

            papers.append(
                {
                    "paper_id": paper_id,
                    "title": title,
                    "authors": meta.get("authors", []),
                    "abstract": r.get("text", ""),
                    "pdf_url": meta.get("pdf_url", ""),
                    "published_date": None,
                    "source": "vector_memory",
                    "metadata": meta,
                }
            )

        return papers

    def _deduplicate_papers(self, papers: list[dict]) -> list[dict]:
        """按 paper_id 去重，保留信息更完整的记录."""
        seen = {}

        for paper in papers:
            paper_id = paper.get("paper_id", "")
            if not paper_id:
                continue

            if paper_id not in seen:
                seen[paper_id] = paper
            else:
                # 保留信息更完整的记录
                existing = seen[paper_id]
                current_score = self._completeness_score(paper)
                existing_score = self._completeness_score(existing)
                if current_score > existing_score:
                    seen[paper_id] = paper

        return list(seen.values())

    @staticmethod
    def _completeness_score(paper: dict) -> int:
        """计算论文信息完整度分数."""
        score = 0
        if paper.get("title"):
            score += 2
        if paper.get("abstract"):
            score += 3
        if paper.get("authors"):
            score += 1
        if paper.get("pdf_url"):
            score += 1
        if paper.get("citation_count", 0) > 0:
            score += 1
        return score

    def retrieve(
        self,
        strategy: str,
        sub_topics: list[str],
        max_papers: int,
    ) -> dict:
        """执行检索.

        Args:
            strategy: keyword / vector / hybrid
            sub_topics: 子主题列表
            max_papers: 最大论文数

        Returns:
            {
                "papers": [...],
                "total_found": int,
                "search_queries": [...],
                "strategy_used": "..."
            }
        """
        strategy = strategy.lower()
        if strategy not in {"keyword", "vector", "hybrid"}:
            strategy = "hybrid"

        all_papers = []
        all_queries = []
        strategy_used = strategy

        if strategy in {"keyword", "hybrid"}:
            keyword_papers, keyword_queries = self._search_keyword(
                sub_topics, max_papers
            )
            all_papers.extend(keyword_papers)
            all_queries.extend(keyword_queries)

        if strategy in {"vector", "hybrid"}:
            vector_papers, vector_queries = self._search_vector(
                sub_topics, max_papers
            )
            all_papers.extend(vector_papers)
            all_queries.extend(vector_queries)

        # 去重
        papers = self._deduplicate_papers(all_papers)

        # 如果结果不足 max_papers 的一半，用另一种搜索方式补充
        if len(papers) < max_papers / 2:
            if strategy in {"keyword", "hybrid"}:
                logger.info("关键词搜索结果不足，用向量搜索补充")
                vector_papers, vector_queries = self._search_vector(
                    sub_topics, max_papers
                )
                papers.extend(vector_papers)
                all_queries.extend(vector_queries)
                papers = self._deduplicate_papers(papers)
                strategy_used = "hybrid (auto fallback)"
            elif strategy == "vector":
                logger.info("向量搜索结果不足，用关键词搜索补充")
                keyword_papers, keyword_queries = self._search_keyword(
                    sub_topics, max_papers
                )
                papers.extend(keyword_papers)
                all_queries.extend(keyword_queries)
                papers = self._deduplicate_papers(papers)
                strategy_used = "keyword (auto fallback)"

        # 限制返回数量
        papers = papers[:max_papers]

        logger.info(
            "检索完成: strategy=%s, total_found=%d, returned=%d",
            strategy_used,
            len(all_papers),
            len(papers),
        )

        return {
            "papers": papers,
            "total_found": len(all_papers),
            "search_queries": all_queries,
            "strategy_used": strategy_used,
        }
