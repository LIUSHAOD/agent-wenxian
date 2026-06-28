"""分析 Agent - 逐篇分析论文."""

import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Optional

from core.llm.deepseek_client import DeepSeekClient
from core.memory.long_term import LongTermMemory
from tools.embedding import get_embedding_client
from tools.pdf_parser import PDFParser

logger = logging.getLogger(__name__)


class AnalyzerAgent:
    """分析 Agent，逐篇提取论文关键信息."""

    _MAX_CONCURRENCY = 3
    _MAX_TEXT_LENGTH = 8000

    def __init__(
        self,
        llm: Optional[DeepSeekClient] = None,
        pdf_parser: Optional[PDFParser] = None,
        long_term_memory: Optional[LongTermMemory] = None,
    ) -> None:
        self.llm = llm or DeepSeekClient()
        self.pdf_parser = pdf_parser or PDFParser(max_pages=30)
        self.long_term_memory = long_term_memory or LongTermMemory()
        self.embedding_client = get_embedding_client()

    def _build_system_prompt(self, focus_areas: Optional[list[str]] = None) -> str:
        focus = ""
        if focus_areas:
            focus = f"\n特别关注以下方面: {', '.join(focus_areas)}"

        return f"""你是一名学术论文分析专家。请对提供的论文进行深入分析，提取以下维度:
1. contribution: 核心贡献 (1-2句话)
2. method: 研究方法/技术路线
3. results: 主要实验结果
4. limitations: 局限性/不足
5. relevance_score: 与主题的相关度 (0-1 浮点数)
6. key_findings: 3-5 条关键发现列表
{focus}
只输出 JSON 格式，不要其他解释。

JSON 格式:
{{
  "contribution": "...",
  "method": "...",
  "results": "...",
  "limitations": "...",
  "relevance_score": 0.85,
  "key_findings": ["...", "..."]
}}"""

    def _extract_json(self, text: str) -> Optional[dict]:
        """从 LLM 输出中提取 JSON."""
        try:
            return json.loads(text.strip())
        except json.JSONDecodeError:
            pass

        patterns = [
            r"```json\s*(.*?)\s*```",
            r"```\s*(.*?)\s*```",
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(1).strip())
                except json.JSONDecodeError:
                    continue

        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass

        return None

    def _validate_analysis(self, analysis: dict) -> dict:
        """验证并补齐分析结果字段."""
        return {
            "contribution": analysis.get("contribution", ""),
            "method": analysis.get("method", ""),
            "results": analysis.get("results", ""),
            "limitations": analysis.get("limitations", ""),
            "relevance_score": self._clamp_relevance(
                analysis.get("relevance_score", 0.5)
            ),
            "key_findings": analysis.get("key_findings", [])[:5],
        }

    @staticmethod
    def _clamp_relevance(score) -> float:
        try:
            score = float(score)
        except (ValueError, TypeError):
            score = 0.5
        return max(0.0, min(1.0, score))

    def _default_analysis(self) -> dict:
        """LLM 解析失败时的默认分析结果."""
        return {
            "contribution": "无法解析分析结果",
            "method": "",
            "results": "",
            "limitations": "",
            "relevance_score": 0.0,
            "key_findings": [],
        }

    def _prepare_paper_text(self, paper: dict, deep_analysis: bool = False) -> tuple[str, str]:
        """准备论文文本用于分析.

        如果 deep_analysis=True 且 paper 有 pdf_url，尝试下载并解析全文。
        否则只使用标题和摘要。
        返回 (combined_text, full_text_source)。
        """
        title = paper.get("title", "")
        abstract = paper.get("abstract", "")

        full_text = ""
        if deep_analysis and paper.get("pdf_url"):
            try:
                parsed = self.pdf_parser.parse_pdf_from_url(paper["pdf_url"])
                full_text = parsed.get("full_text", "")
                logger.debug("解析 PDF 成功: %s, 长度: %d", title, len(full_text))
            except Exception as e:
                logger.warning("解析 PDF 失败 [%s]: %s", title, e)

        # 组合标题、摘要、全文
        combined = f"标题: {title}\n\n摘要: {abstract}\n\n全文:\n{full_text}"
        if len(combined) > self._MAX_TEXT_LENGTH:
            combined = combined[: self._MAX_TEXT_LENGTH] + "\n...[截断]"

        return combined, full_text

    def analyze(
        self,
        paper: dict,
        focus_areas: Optional[list[str]] = None,
        deep_analysis: bool = False,
    ) -> dict:
        """分析单篇论文.

        Args:
            paper: 论文字典
            focus_areas: 关注领域
            deep_analysis: 是否解析 PDF 全文

        Returns:
            {"paper_id": "...", "analysis": {...}, "analyzed_at": "..."}
        """
        paper_id = paper.get("paper_id", "")
        title = paper.get("title", "")

        logger.info("分析论文: %s", title or paper_id)

        combined_text, full_text = self._prepare_paper_text(paper, deep_analysis=deep_analysis)

        messages = [
            {"role": "system", "content": self._build_system_prompt(focus_areas)},
            {
                "role": "user",
                "content": f"请分析以下论文:\n\n{combined_text}",
            },
        ]

        try:
            response = self.llm.chat(messages, temperature=0.3, max_tokens=2048)
            parsed = self._extract_json(response)

            if parsed is None:
                logger.warning("分析论文时无法解析 LLM 输出: %s", title)
                analysis = self._default_analysis()
            else:
                analysis = self._validate_analysis(parsed)

        except Exception as e:
            logger.error("分析论文失败 [%s]: %s", title, e)
            analysis = self._default_analysis()

        result = {
            "paper_id": paper_id,
            "title": title,
            "analysis": analysis,
            "analyzed_at": datetime.now(timezone.utc).isoformat(),
        }

        # 存入长期记忆
        self._save_analysis_to_memory(paper, analysis)

        return result

    def _save_analysis_to_memory(self, paper: dict, analysis: dict) -> None:
        """将分析结果存入长期记忆."""
        try:
            content = {
                "contribution": analysis.get("contribution", ""),
                "method": analysis.get("method", ""),
                "results": analysis.get("results", ""),
                "limitations": analysis.get("limitations", ""),
                "key_findings": analysis.get("key_findings", []),
                "relevance_score": analysis.get("relevance_score", 0),
            }

            # 生成 embedding
            text_for_embedding = f"{paper.get('title', '')}\n{paper.get('abstract', '')}\n{content['contribution']}"
            embedding = self.embedding_client.embed_text(text_for_embedding)

            self.long_term_memory.add_memory(
                memory_type="paper_analysis",
                topic=paper.get("title", ""),
                content=content,
                tags=["paper_analysis"],
                embedding=embedding,
                metadata={
                    "paper_id": paper.get("paper_id", ""),
                    "source": paper.get("source", ""),
                    "title": paper.get("title", ""),
                },
            )
        except Exception as e:
            logger.warning("保存分析结果到长期记忆失败: %s", e)

    def analyze_batch(
        self,
        papers: list[dict],
        focus_areas: Optional[list[str]] = None,
        max_workers: int = 3,
        deep_analysis: bool = False,
    ) -> list[dict]:
        """批量分析论文，限制并发数."""
        max_workers = min(max_workers, self._MAX_CONCURRENCY)
        results = []

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(self.analyze, paper, focus_areas, deep_analysis): paper
                for paper in papers
            }

            for future in as_completed(futures):
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    paper = futures[future]
                    logger.error("批量分析论文失败 [%s]: %s", paper.get("title", ""), e)

        # 按原始顺序排序
        paper_id_to_result = {r["paper_id"]: r for r in results}
        ordered = []
        for paper in papers:
            if paper.get("paper_id") in paper_id_to_result:
                ordered.append(paper_id_to_result[paper["paper_id"]])

        return ordered
