# 使用 Python 3.12 轻量镜像
FROM python:3.12-slim

# 设置工作目录
WORKDIR /app

# 安装系统依赖（部分 Python 包编译需要）
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    libc6-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# 安装 uv
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

# 复制项目文件
COPY pyproject.toml uv.lock ./
COPY README.md ./
COPY .env.example ./

# 安装依赖
RUN uv sync --no-dev

# 复制源代码
COPY agents/ ./agents/
COPY config/ ./config/
COPY core/ ./core/
COPY frontend/ ./frontend/
COPY graph/ ./graph/
COPY tools/ ./tools/
COPY main.py ./

# 创建日志目录
RUN mkdir -p /app/logs

# 暴露 Streamlit 端口
EXPOSE 8501

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8501/_stcore/health || exit 1

# 启动 Streamlit
CMD ["uv", "run", "streamlit", "run", "frontend/app.py", "--server.address=0.0.0.0", "--server.port=8501"]
