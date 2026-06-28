"""PDF 解析工具.

使用 pdfplumber 作为主要解析器，PyPDF2 作为备选。
"""

import io
import logging
import re
import tempfile
from typing import Optional
from urllib.parse import urlparse

import requests

logger = logging.getLogger(__name__)


def _clean_text(text: str) -> str:
    """清理 PDF 提取的文本."""
    if not text:
        return ""
    # 去除多余空白行
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    # 修复断行（行尾单个换行，且下一行以小写开头）
    text = re.sub(r"([a-zA-Z0-9,;])\n([a-z])", r"\1 \2", text)
    # 去除首尾空白
    text = text.strip()
    return text


class PDFParser:
    """PDF 解析器."""

    _MAX_PAGES = 50

    def __init__(self, max_pages: int = 50) -> None:
        self.max_pages = max_pages

    def _download_to_temp(self, url: str) -> str:
        """下载 PDF 到临时文件，返回路径."""
        try:
            response = requests.get(url, timeout=60, stream=True)
            response.raise_for_status()
        except requests.RequestException as e:
            raise RuntimeError(f"下载 PDF 失败: {e}") from e

        # 检查 Content-Type
        content_type = response.headers.get("Content-Type", "")
        if "pdf" not in content_type.lower():
            logger.warning("URL 返回的 Content-Type 不是 PDF: %s", content_type)

        suffix = ".pdf"
        parsed = urlparse(url)
        if parsed.path.endswith(".pdf"):
            suffix = ".pdf"

        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            for chunk in response.iter_content(chunk_size=8192):
                if chunk:
                    tmp.write(chunk)
            return tmp.name

    def _extract_with_pdfplumber(self, file_path: str) -> dict:
        """使用 pdfplumber 解析 PDF."""
        import pdfplumber

        result = {
            "title": "",
            "authors": [],
            "abstract": "",
            "full_text": "",
            "sections": [],
            "page_count": 0,
            "metadata": {},
        }

        with pdfplumber.open(file_path) as pdf:
            page_count = min(len(pdf.pages), self.max_pages)
            result["page_count"] = len(pdf.pages)

            pages_text = []
            for i in range(page_count):
                page = pdf.pages[i]
                text = page.extract_text()
                if text:
                    pages_text.append(text)

            full_text = "\n\n".join(pages_text)
            result["full_text"] = _clean_text(full_text)

            # 尝试从第一页提取标题和作者
            if pdf.pages:
                first_page_text = pdf.pages[0].extract_text() or ""
                result["metadata"]["first_page"] = first_page_text[:2000]

        return result

    def _extract_with_pypdf2(self, file_path: str) -> dict:
        """使用 PyPDF2 作为备选解析器."""
        from PyPDF2 import PdfReader

        result = {
            "title": "",
            "authors": [],
            "abstract": "",
            "full_text": "",
            "sections": [],
            "page_count": 0,
            "metadata": {},
        }

        try:
            reader = PdfReader(file_path)
            result["page_count"] = len(reader.pages)

            pages_text = []
            page_count = min(len(reader.pages), self.max_pages)
            for i in range(page_count):
                page = reader.pages[i]
                text = page.extract_text()
                if text:
                    pages_text.append(text)

            full_text = "\n\n".join(pages_text)
            result["full_text"] = _clean_text(full_text)

            # 读取 PDF 元数据
            meta = reader.metadata
            if meta:
                result["metadata"]["title"] = meta.title or ""
                result["metadata"]["author"] = meta.author or ""
                result["metadata"]["producer"] = meta.producer or ""

        except Exception as e:
            logger.error("PyPDF2 解析失败: %s", e)
            raise

        return result

    def _is_scanned_pdf(self, text: str, page_count: int) -> bool:
        """简单判断是否为扫描版 PDF."""
        if page_count == 0:
            return False
        avg_chars = len(text) / page_count
        # 如果平均每页字符数少于 100，很可能是扫描版
        return avg_chars < 100

    def parse_pdf(self, file_path: str) -> dict:
        """解析本地 PDF 文件.

        Args:
            file_path: PDF 文件路径

        Returns:
            解析结果字典
        """
        logger.info("解析 PDF: %s", file_path)

        # 优先使用 pdfplumber
        try:
            result = self._extract_with_pdfplumber(file_path)
        except Exception as e:
            logger.warning("pdfplumber 解析失败，尝试 PyPDF2: %s", e)
            result = self._extract_with_pypdf2(file_path)

        # 扫描版检测
        if self._is_scanned_pdf(result.get("full_text", ""), result.get("page_count", 0)):
            logger.warning("该 PDF 可能是扫描版，无法提取文本，建议使用 OCR")
            result["is_scanned"] = True
        else:
            result["is_scanned"] = False

        return result

    def parse_pdf_from_url(self, url: str) -> dict:
        """从 URL 下载并解析 PDF."""
        logger.info("下载并解析 PDF: %s", url)
        temp_path = self._download_to_temp(url)
        try:
            return self.parse_pdf(temp_path)
        finally:
            import os
            try:
                os.unlink(temp_path)
            except OSError:
                pass

    def extract_text(self, file_path: str) -> str:
        """仅提取 PDF 全文文本."""
        result = self.parse_pdf(file_path)
        return result.get("full_text", "")

    def extract_metadata(self, file_path: str) -> dict:
        """仅提取 PDF 元数据."""
        result = self.parse_pdf(file_path)
        return result.get("metadata", {})
