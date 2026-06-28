"""应用日志配置."""

import logging
import sys
from pathlib import Path


LOG_DIR = Path(__file__).parent.parent / "logs"
LOG_FILE = LOG_DIR / "deepreview.log"


def setup_logging(level: int = logging.INFO) -> None:
    """配置日志同时输出到控制台和文件."""
    LOG_DIR.mkdir(exist_ok=True)

    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stdout)]

    try:
        file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
        file_handler.setFormatter(formatter)
        handlers.append(file_handler)
    except Exception as e:
        logging.warning("无法创建文件日志处理器: %s", e)

    logging.basicConfig(
        level=level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        handlers=handlers,
        force=True,
    )


def get_recent_logs(lines: int = 100) -> str:
    """读取最近的日志内容."""
    if not LOG_FILE.exists():
        return "暂无日志"

    try:
        with open(LOG_FILE, "r", encoding="utf-8") as f:
            all_lines = f.readlines()
        return "".join(all_lines[-lines:])
    except Exception as e:
        return f"读取日志失败: {e}"
