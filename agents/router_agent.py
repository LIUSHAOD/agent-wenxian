"""路由 Agent - 决定检索策略."""

import json
import logging
import re
from typing import Optional

from core.llm.deepseek_client import DeepSeekClient

logger = logging.getLogger(__name__)


class RouterAgent:
    """路由 Agent，根据用户主题分解任务并选择检索策略."""

    def __init__(self, llm: Optional[DeepSeekClient] = None) -> None:
        self.llm = llm or DeepSeekClient()

    def _build_system_prompt(self) -> str:
        return """你是一个学术研究路由专家。根据用户输入的研究主题，你需要:
1. 将主题分解为 2-5 个子主题
2. 选择最合适的检索策略: keyword(关键词), vector(向量), hybrid(混合)
3. 估计需要检索的论文数量 (10-50篇)
4. **子主题必须使用英文表达**，便于检索 ArXiv / Semantic Scholar 等国际学术数据库
5. 如果用户输入是中文，请先将主题翻译成英文，再用英文生成子主题
只输出 JSON 格式，不要其他解释。

JSON 格式如下:
{
  "strategy": "keyword|vector|hybrid",
  "sub_topics": ["sub topic 1", "sub topic 2"],
  "max_papers": 20,
  "reasoning": "选择理由（中文即可）"
}"""

    def _extract_json(self, text: str) -> Optional[dict]:
        """从 LLM 输出中提取 JSON."""
        # 尝试直接解析
        try:
            return json.loads(text.strip())
        except json.JSONDecodeError:
            pass

        # 尝试从 markdown 代码块中提取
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

        # 尝试匹配第一个 {} 块
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(0))
            except json.JSONDecodeError:
                pass

        return None

    @staticmethod
    def _contains_chinese(text: str) -> bool:
        """检查文本是否包含中文字符."""
        if not text:
            return False
        return bool(re.search(r"[一-鿿]", text))

    def _translate_sub_topics(self, sub_topics: list[str]) -> list[str]:
        """如果子主题包含中文，尝试调用 LLM 翻译成英文."""
        if not sub_topics:
            return sub_topics

        # 如果全部已经是英文，直接返回
        if not any(self._contains_chinese(t) for t in sub_topics):
            return sub_topics

        translation_prompt = """请将以下学术研究子主题翻译成英文短句，保持学术检索友好。
只输出 JSON 数组，不要其他解释。

示例输入: ["深度学习", "自然语言处理"]
示例输出: ["deep learning", "natural language processing"]

输入: {sub_topics}
输出:""".format(
            sub_topics=json.dumps(sub_topics, ensure_ascii=False)
        )

        messages = [
            {"role": "system", "content": "你是一个学术翻译助手。"},
            {"role": "user", "content": translation_prompt},
        ]

        try:
            response = self.llm.chat(messages, temperature=0.1, max_tokens=512)
            parsed = self._extract_json(response)
            if isinstance(parsed, list) and parsed:
                return [str(t).strip() for t in parsed if str(t).strip()]
            if isinstance(parsed, dict) and "sub_topics" in parsed:
                return [str(t).strip() for t in parsed["sub_topics"] if str(t).strip()]
        except Exception as e:
            logger.warning("子主题翻译失败: %s", e)

        # 翻译失败时，做简单清理 fallback
        return [self._clean_sub_topic(t) for t in sub_topics]

    @staticmethod
    def _clean_sub_topic(text: str) -> str:
        """清理子主题，移除序号、引号等多余字符."""
        if not text:
            return "general"
        # 移除开头序号如 "1. ", "1) ", "- "
        cleaned = re.sub(r"^(\d+[\.\)）]\s*|-\s*)", "", text.strip())
        # 移除常见引号与书名号
        quote_chars = '\"\'《》【】'
        cleaned = cleaned.strip(quote_chars)
        return cleaned.strip() or "general"

    def _validate_result(
        self, result: dict, preferences: Optional[dict] = None
    ) -> dict:
        """验证并补齐结果字段."""
        valid_strategies = {"keyword", "vector", "hybrid"}
        strategy = result.get("strategy", "hybrid")
        if strategy not in valid_strategies:
            strategy = "hybrid"

        # 如果用户偏好指定了策略且合法，优先使用
        if preferences and preferences.get("strategy") in valid_strategies:
            strategy = preferences["strategy"]

        sub_topics = result.get("sub_topics", [])
        if not isinstance(sub_topics, list) or len(sub_topics) == 0:
            sub_topics = [result.get("topic", "")] if "topic" in result else ["general"]

        # 清理并翻译子主题为英文
        sub_topics = [self._clean_sub_topic(t) for t in sub_topics if t]
        sub_topics = self._translate_sub_topics(sub_topics)

        max_papers = result.get("max_papers", 20)
        try:
            max_papers = int(max_papers)
        except (ValueError, TypeError):
            max_papers = 20
        max_papers = max(10, min(50, max_papers))

        # 如果用户偏好指定了 max_papers，强制使用用户设置
        if preferences and "max_papers" in preferences:
            try:
                user_max = int(preferences["max_papers"])
                max_papers = max(10, min(50, user_max))
            except (ValueError, TypeError):
                pass

        return {
            "strategy": strategy,
            "sub_topics": sub_topics[:5],
            "max_papers": max_papers,
            "reasoning": result.get("reasoning", "使用默认策略"),
        }

    def _default_result(self, preferences: Optional[dict] = None) -> dict:
        """LLM 解析失败时的默认结果."""
        max_papers = 20
        if preferences and "max_papers" in preferences:
            try:
                max_papers = int(preferences["max_papers"])
                max_papers = max(10, min(50, max_papers))
            except (ValueError, TypeError):
                pass
        return {
            "strategy": "hybrid",
            "sub_topics": ["related research"],
            "max_papers": max_papers,
            "reasoning": "LLM 输出解析失败，使用默认 hybrid 策略",
        }

    def route(self, topic: str, preferences: Optional[dict] = None) -> dict:
        """根据主题生成检索策略.

        Args:
            topic: 用户输入的研究主题
            preferences: 用户偏好，如 {"strategy": "keyword", "max_papers": 30}

        Returns:
            {"strategy": "...", "sub_topics": [...], "max_papers": int, "reasoning": "..."}
        """
        if not topic or not topic.strip():
            raise ValueError("主题不能为空")

        pref_str = ""
        if preferences:
            pref_str = f"\n用户偏好: {json.dumps(preferences, ensure_ascii=False)}"

        user_prompt = f"研究主题: {topic}{pref_str}\n请输出 JSON 格式的检索策略。"

        messages = [
            {"role": "system", "content": self._build_system_prompt()},
            {"role": "user", "content": user_prompt},
        ]

        try:
            response = self.llm.chat(messages, temperature=0.3, max_tokens=1024)
            logger.debug("RouterAgent LLM 输出: %s", response)

            parsed = self._extract_json(response)
            if parsed is None:
                logger.warning("RouterAgent 无法解析 LLM 输出，使用默认策略")
                return self._default_result(preferences=preferences)

            result = self._validate_result(parsed, preferences=preferences)
            result["topic"] = topic
            return result

        except Exception as e:
            logger.error("RouterAgent 调用失败: %s", e)
            return self._default_result(preferences=preferences)
