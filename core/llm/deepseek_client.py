"""DeepSeek-V4-Pro API 客户端封装."""

import json
import logging
import time
from typing import Generator, Optional

import requests

from config.settings import get_settings

logger = logging.getLogger(__name__)


class DeepSeekClient:
    """DeepSeek API 客户端."""

    def __init__(self) -> None:
        settings = get_settings()
        self.api_key = settings.deepseek_api_key
        self.base_url = settings.deepseek_base_url.rstrip("/")
        self.timeout = 120
        self.max_retries = 3
        self.retry_delay = 2

    def _build_headers(self) -> dict:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def _request(
        self,
        endpoint: str,
        payload: dict,
        stream: bool = False,
        retries: int = 0,
    ) -> requests.Response:
        """发送请求，带重试机制."""
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        headers = self._build_headers()

        try:
            response = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=self.timeout,
                stream=stream,
            )

            # 速率限制：等待后重试
            if response.status_code == 429 and retries < self.max_retries:
                wait = self.retry_delay * (2 ** retries)
                logger.warning("DeepSeek 速率限制，等待 %d 秒后重试", wait)
                time.sleep(wait)
                return self._request(endpoint, payload, stream, retries + 1)

            response.raise_for_status()
            return response

        except requests.Timeout as e:
            if retries < self.max_retries:
                wait = self.retry_delay * (2 ** retries)
                logger.warning("DeepSeek 超时，%d 秒后重试", wait)
                time.sleep(wait)
                return self._request(endpoint, payload, stream, retries + 1)
            raise RuntimeError(f"DeepSeek API 请求超时: {e}") from e

        except requests.HTTPError as e:
            raise RuntimeError(f"DeepSeek API HTTP 错误: {e}") from e

        except requests.RequestException as e:
            if retries < self.max_retries:
                wait = self.retry_delay * (2 ** retries)
                logger.warning("DeepSeek 请求异常: %s，%d 秒后重试", e, wait)
                time.sleep(wait)
                return self._request(endpoint, payload, stream, retries + 1)
            raise RuntimeError(f"DeepSeek API 请求失败: {e}") from e

    def _log_usage(self, usage: dict) -> None:
        """记录 token 使用量."""
        if usage:
            logger.info(
                "DeepSeek token 使用: prompt=%s, completion=%s, total=%s",
                usage.get("prompt_tokens", "-"),
                usage.get("completion_tokens", "-"),
                usage.get("total_tokens", "-"),
            )

    def chat(
        self,
        messages: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 4096,
        model: Optional[str] = None,
    ) -> str:
        """发送非流式聊天请求，返回文本内容.

        Args:
            messages: 消息列表，格式 [{"role": "system"/"user"/"assistant", "content": "..."}]
            temperature: 温度
            max_tokens: 最大 token 数
            model: 模型名，默认 deepseek-chat

        Returns:
            LLM 生成的文本
        """
        payload = {
            "model": model or "deepseek-chat",
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        response = self._request("/chat/completions", payload)
        data = response.json()

        self._log_usage(data.get("usage", {}))

        if "choices" not in data or not data["choices"]:
            raise RuntimeError(f"DeepSeek 返回异常: {data}")

        return data["choices"][0]["message"]["content"]

    def chat_with_tools(
        self,
        messages: list[dict],
        tools: list[dict],
        temperature: float = 0.7,
        model: Optional[str] = None,
    ) -> dict:
        """发送带工具定义的聊天请求，返回包含 tool_calls 的 message 对象.

        Args:
            messages: 消息列表
            tools: 工具定义列表，OpenAI 格式
            temperature: 温度

        Returns:
            message 对象，格式 {"role": "assistant", "content": "...", "tool_calls": [...]}
        """
        payload = {
            "model": model or "deepseek-chat",
            "messages": messages,
            "tools": tools,
            "temperature": temperature,
        }

        response = self._request("/chat/completions", payload)
        data = response.json()

        self._log_usage(data.get("usage", {}))

        if "choices" not in data or not data["choices"]:
            raise RuntimeError(f"DeepSeek 返回异常: {data}")

        return data["choices"][0]["message"]

    def stream_chat(
        self,
        messages: list[dict],
        temperature: float = 0.7,
        max_tokens: int = 4096,
        model: Optional[str] = None,
    ) -> Generator[str, None, None]:
        """流式聊天，逐字返回生成内容.

        Args:
            messages: 消息列表
            temperature: 温度
            max_tokens: 最大 token 数

        Yields:
            每个 chunk 的文本内容
        """
        payload = {
            "model": model or "deepseek-chat",
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }

        response = self._request("/chat/completions", payload, stream=True)

        for line in response.iter_lines():
            if not line:
                continue

            line = line.decode("utf-8")
            if not line.startswith("data: "):
                continue

            data_str = line[6:]
            if data_str == "[DONE]":
                break

            try:
                chunk = json.loads(data_str)
                delta = chunk.get("choices", [{}])[0].get("delta", {})
                content = delta.get("content", "")
                if content:
                    yield content
            except json.JSONDecodeError:
                logger.warning("无法解析流式 chunk: %s", data_str)
                continue
