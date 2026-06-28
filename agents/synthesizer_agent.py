"""综述 Agent - 生成结构化文献综述."""

import json
import logging
import re
from typing import Optional

from core.llm.deepseek_client import DeepSeekClient

logger = logging.getLogger(__name__)


class SynthesizerAgent:
    """综述 Agent，整合分析结果生成结构化 Markdown 综述."""

    def __init__(self, llm: Optional[DeepSeekClient] = None) -> None:
        self.llm = llm or DeepSeekClient()

    def _build_system_prompt(self) -> str:
        return """你是资深学术综述作者，擅长生成结构清晰、逻辑严谨的文献综述。

请根据提供的分析结果，生成一篇结构化的中文文献综述。必须包含以下章节:
1. 引言 (研究背景与动机，约500字)
2. 相关研究分类 (按方法/应用领域分类，包含 Markdown 表格)
3. 方法对比 (各论文方法的优缺点对比，包含 Markdown 表格)
4. 实验结果汇总 (关键指标对比，包含 Markdown 表格)
5. 研究趋势与开放问题 (未来方向，约1000字)
6. 结论 (约500字)

要求:
- 使用 [1], [2] 等格式引用具体论文
- 每个章节内容充实，逻辑连贯
- 表格使用标准 Markdown 格式
- 直接输出 Markdown 文本，不要加 ```markdown 代码块包裹
- 不要输出 JSON"""

    def _build_user_prompt(
        self,
        topic: str,
        analysis_results: list[dict],
        style: str = "academic",
    ) -> str:
        # 构建引用列表
        citations = []
        for i, result in enumerate(analysis_results, 1):
            citations.append(
                {
                    "index": i,
                    "paper_id": result.get("paper_id", ""),
                    "title": result.get("title", "未知标题"),
                }
            )

        prompt = f"""研究主题: {topic}
写作风格: {style}

分析结果:
{json.dumps(analysis_results, ensure_ascii=False, indent=2)}

引用列表:
{json.dumps(citations, ensure_ascii=False, indent=2)}

请基于以上分析结果生成完整的文献综述 Markdown。"""

        return prompt

    def _split_sections(self, markdown: str) -> list[dict]:
        """将 Markdown 内容按章节拆分."""
        # 按 # 或 ## 开头的标题拆分
        pattern = r"\n(?=##?\s+\d*\.?\s*)"
        parts = re.split(pattern, markdown)

        sections = []
        for part in parts:
            part = part.strip()
            if not part:
                continue

            # 提取标题
            match = re.match(r"^(##?\s+\d*\.?\s*)(.+?)(?:\n|$)", part)
            if match:
                heading = match.group(2).strip()
                content = part[match.end():].strip()
            else:
                heading = "未命名章节"
                content = part

            sections.append(
                {
                    "heading": heading,
                    "content": content,
                    "word_count": len(content.replace(" ", "").replace("\n", "")),
                }
            )

        return sections

    def _extract_citations(self, markdown: str) -> list[dict]:
        """从 Markdown 中提取引用标记."""
        found = set(re.findall(r"\[(\d+)\]", markdown))
        citations = []
        for idx in sorted(int(x) for x in found):
            citations.append({"index": idx})
        return citations

    def synthesize(
        self,
        analysis_results: list[dict],
        topic: str,
        style: str = "academic",
    ) -> dict:
        """生成综述.

        Args:
            analysis_results: 分析结果列表
            topic: 研究主题
            style: 写作风格

        Returns:
            {
                "sections": [...],
                "citations": [...],
                "total_word_count": int,
                "markdown_content": "..."
            }
        """
        if not analysis_results:
            raise ValueError("分析结果不能为空")

        messages = [
            {"role": "system", "content": self._build_system_prompt()},
            {
                "role": "user",
                "content": self._build_user_prompt(topic, analysis_results, style),
            },
        ]

        try:
            markdown = self.llm.chat(messages, temperature=0.5, max_tokens=8192)
            logger.debug("综述生成完成，长度: %d", len(markdown))
        except Exception as e:
            logger.error("综述生成失败: %s", e)
            raise

        sections = self._split_sections(markdown)
        citations = self._extract_citations(markdown)
        total_word_count = sum(s["word_count"] for s in sections)

        return {
            "sections": sections,
            "citations": citations,
            "total_word_count": total_word_count,
            "markdown_content": markdown,
        }

    def refine_section(
        self,
        section_index: int,
        feedback: str,
        current_draft: list[dict],
        topic: str = "",
    ) -> dict:
        """根据用户反馈修改指定章节.

        Args:
            section_index: 章节索引
            feedback: 用户反馈
            current_draft: 当前 draft_sections 列表
            topic: 主题

        Returns:
            {"section": {...}, "markdown_content": "..."}
        """
        if section_index < 0 or section_index >= len(current_draft):
            raise ValueError("章节索引越界")

        section = current_draft[section_index]

        prompt = f"""研究主题: {topic}

当前章节标题: {section['heading']}
当前章节内容:
{section['content']}

用户反馈:
{feedback}

请根据用户反馈修改上述章节，直接输出修改后的 Markdown 内容（仅该章节内容，不需要标题）。"""

        messages = [
            {
                "role": "system",
                "content": "你是学术综述编辑，擅长根据反馈优化章节内容。",
            },
            {"role": "user", "content": prompt},
        ]

        try:
            refined_content = self.llm.chat(messages, temperature=0.5, max_tokens=4096)
            section["content"] = refined_content.strip()
            section["word_count"] = len(
                refined_content.replace(" ", "").replace("\n", "")
            )

            # 重新组装完整 Markdown
            markdown_content = "\n\n".join(
                f"## {s['heading']}\n\n{s['content']}" for s in current_draft
            )

            return {"section": section, "markdown_content": markdown_content}
        except Exception as e:
            logger.error("章节修改失败: %s", e)
            raise
