"""DeepReview Streamlit 主应用."""

import logging
import sys
from pathlib import Path

# Streamlit 以 frontend/app.py 为入口运行时，工作目录是 frontend/，
# 需要把项目根目录加入 Python 路径，才能导入 core、graph、agents 等模块。
project_root = Path(__file__).parent.parent.resolve()
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

import streamlit as st

from core.executor import ReviewExecutor
from core.logging_config import setup_logging
from core.mongodb_client import MongoDBClient

setup_logging()
logger = logging.getLogger(__name__)

st.set_page_config(
    page_title="DeepReview - 智能文献综述",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def get_executor() -> ReviewExecutor:
    """缓存 Executor 实例."""
    return ReviewExecutor()


def init_session_state() -> None:
    """初始化 session_state."""
    defaults = {
        "current_task_id": None,
        "page": "topic",
        "messages": [],
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def check_mongodb_status() -> tuple[bool, str]:
    """检查 MongoDB 连接状态."""
    try:
        ok = MongoDBClient.get_instance().ping()
        return ok, "已连接" if ok else "未连接"
    except Exception as e:
        return False, f"错误: {e}"


def render_sidebar() -> None:
    """渲染侧边栏."""
    with st.sidebar:
        st.title("📚 DeepReview")
        st.caption("智能学术文献综述生成系统")

        st.divider()

        # 导航
        st.subheader("导航")
        pages = {
            "topic": "📝 新建任务",
            "progress": "⏳ 任务进度",
            "result": "📄 查看结果",
            "history": "🕘 历史记录",
        }
        for page_key, page_label in pages.items():
            if st.button(page_label, use_container_width=True):
                st.session_state.page = page_key
                st.rerun()

        st.divider()

        # 系统状态
        st.subheader("系统状态")
        mongodb_ok, mongodb_msg = check_mongodb_status()
        st.markdown(
            f"{'🟢' if mongodb_ok else '🔴'} **MongoDB**: {mongodb_msg}"
        )

        try:
            from config.settings import get_settings

            settings = get_settings()
            st.markdown("🟢 **DeepSeek API**: 已配置" if settings.deepseek_api_key else "🔴 **DeepSeek API**: 未配置")
            st.markdown("🟢 **Embedding**: 已配置" if settings.bailian_api_key else "🔴 **Embedding**: 未配置")
        except Exception as e:
            st.markdown(f"🔴 **配置加载失败**: {e}")


def render_main() -> None:
    """根据当前页面渲染主区域."""
    page = st.session_state.page

    executor = get_executor()

    if page == "topic":
        from frontend.page_modules import _01_topic as topic_page

        topic_page.render(executor)
    elif page == "progress":
        from frontend.page_modules import _02_progress as progress_page

        progress_page.render(executor)
    elif page == "result":
        from frontend.page_modules import _03_result as result_page

        result_page.render(executor)
    elif page == "history":
        render_history(executor)


def render_history(executor: ReviewExecutor) -> None:
    """渲染历史记录页面."""
    st.title("🕘 历史任务")

    tasks = executor.list_tasks(limit=20)

    if not tasks:
        st.info("暂无历史任务")
        return

    for task in tasks:
        with st.container(border=True):
            col1, col2, col3 = st.columns([3, 2, 1])
            with col1:
                st.write(f"**{task['topic']}**")
                st.caption(f"创建时间: {task.get('created_at', '')}")
            with col2:
                status_label = {
                    "pending": "⏳ 待处理",
                    "retrieving": "🔍 检索中",
                    "analyzing": "🧠 分析中",
                    "synthesizing": "✍️ 综述中",
                    "reviewing": "👤 待确认",
                    "completed": "✅ 已完成",
                    "failed": "❌ 失败",
                }.get(task["status"], task["status"])
                st.write(status_label)
            with col3:
                if st.button("查看", key=f"history_{task['task_id']}"):
                    st.session_state.current_task_id = task["task_id"]
                    if task["status"] == "completed":
                        st.session_state.page = "result"
                    else:
                        st.session_state.page = "progress"
                    st.rerun()


def main() -> None:
    logger.info("DeepReview Streamlit 应用启动")
    init_session_state()
    render_sidebar()
    render_main()


if __name__ == "__main__":
    main()
