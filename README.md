# DeepReview 项目文档

智能学术文献综述生成系统。用户输入研究主题后，系统自动规划检索策略、检索论文、分析论文并生成综述报告。

---

## 1. 项目概述

DeepReview 是一个基于多 Agent 协作的学术文献综述工作流：

- **路由 Agent**：分析主题，拆分子主题，选择检索策略
- **检索 Agent**：从 ArXiv / Semantic Scholar / 向量记忆中检索论文
- **分析 Agent**：逐篇提取论文贡献、方法、结果、局限性
- **综述 Agent**：整合分析结果生成 Markdown 综述
- **人工确认**：在每个关键节点暂停，允许用户确认或干预

工作流基于 **LangGraph 1.2.4** 实现，使用 `interrupt()` 实现 human-in-the-loop；状态持久化到 **MongoDB**，支持 Streamlit 重启后断点续传。

---

## 2. 目录结构

```
文献agent/
├── agents/                 # 业务 Agent
│   ├── router_agent.py     # 路由 Agent
│   ├── retriever_agent.py  # 检索 Agent
│   ├── analyzer_agent.py   # 分析 Agent
│   └── synthesizer_agent.py# 综述 Agent
├── config/                 # 配置
│   └── settings.py         # Pydantic Settings 配置管理
├── core/                   # 核心基础设施
│   ├── checkpoint.py       # MongoDB Checkpoint 持久化
│   ├── executor.py         # 任务执行器（封装 LangGraph）
│   ├── logging_config.py   # 日志配置
│   ├── mongodb_client.py   # MongoDB 客户端
│   ├── llm/                # LLM 客户端
│   │   └── deepseek_client.py
│   └── memory/             # 记忆系统
│       ├── long_term.py    # 长期记忆
│       ├── short_term.py   # 短期记忆
│       └── vector_store.py # 向量存储
├── frontend/               # Streamlit 前端
│   ├── app.py              # 主应用入口
│   └── page_modules/       # 页面模块
│       ├── _01_topic.py    # 新建任务页
│       ├── _02_progress.py # 任务进度页
│       └── _03_result.py   # 结果查看页
├── graph/                  # LangGraph 工作流
│   ├── builder.py          # 图构建与编译
│   ├── edges.py            # 边路由逻辑
│   ├── nodes.py            # 节点函数
│   └── state.py            # 状态定义
├── tools/                  # 工具
│   ├── arxiv_search.py     # ArXiv API 检索
│   ├── embedding.py        # Embedding 客户端
│   ├── pdf_parser.py       # PDF 解析
│   └── semantic_search.py  # Semantic Scholar API 检索
├── tests/                  # 测试
│   ├── test_executor.py
│   ├── test_graph.py
│   ├── test_mongodb_connection.py
│   └── test_executor.py
├── main.py                 # CLI/脚本入口
├── pyproject.toml          # 项目依赖
└── .env.example            # 环境变量示例
```

---

## 3. 各模块详解

### 3.1 `agents/` - 业务 Agent

#### `router_agent.py`

**职责**：根据用户主题生成检索策略。

**核心方法**：
- `route(topic, preferences)`：调用 DeepSeek LLM，返回 JSON 包含
  - `strategy`: `keyword` / `vector` / `hybrid`
  - `sub_topics`: 英文子主题列表（自动翻译/校验）
  - `max_papers`: 论文数量
  - `reasoning`: 选择理由

**关键逻辑**：
- 系统提示强制要求输出英文子主题
- 如果 LLM 返回中文，会自动调用 LLM 翻译成英文
- 支持用户偏好覆盖：`strategy`、`max_papers`

#### `retriever_agent.py`

**职责**：根据策略检索论文。

**数据源**：
- **ArXiv**：通过 `arxiv_search.py`，使用 `requests` + `feedparser`
- **Semantic Scholar**：通过 `semantic_search.py`，需配置 API Key
- **Vector Memory**：通过 `vector_store.py`，基于 Embedding 相似度检索

**核心逻辑**：
- `retrieve(strategy, sub_topics, max_papers)`
- 每个子主题分配 `max(10, max_papers // len(sub_topics))` 篇搜索上限
- 自动去重（按 `paper_id`，保留信息更完整的记录）
- 结果不足时自动 fallback 到另一种搜索方式
- 补充检索时合并已有论文并去重

#### `analyzer_agent.py`

**职责**：逐篇分析论文，提取关键信息。

**输出维度**：
- `contribution`: 核心贡献
- `method`: 研究方法
- `results`: 实验结果
- `limitations`: 局限性
- `relevance_score`: 相关度 0-1
- `key_findings`: 关键发现列表

**关键逻辑**：
- 默认只使用标题 + 摘要
- 勾选“深度分析”时才下载并解析 PDF 全文
- 分析结果存入长期记忆（向量 + 元数据）

#### `synthesizer_agent.py`

**职责**：整合所有论文分析结果，生成 Markdown 综述。

**输出**：
- `markdown_content`: 综述正文
- `sections`: 分章节内容
- `citations`: 引用列表
- `total_word_count`: 字数统计

---

### 3.2 `core/` - 核心基础设施

#### `executor.py`

**职责**：封装 LangGraph，提供任务级 API。

**核心方法**：
- `start_task(topic, config)`: 创建任务并启动工作流
- `submit_human_feedback(task_id, feedback)`: 提交人工反馈，继续执行
- `get_task_status(task_id)`: 获取任务状态（优先读 MongoDB）
- `get_task_result(task_id)`: 获取最终结果
- `list_tasks(limit)`: 列出历史任务

**关键设计**：
- 每个任务对应一个 LangGraph `thread_id`
- 使用 `graph.get_state().values` 更新 MongoDB 任务记录
- 仅在运行中阶段同步图状态，等待阶段直接返回缓存

#### `checkpoint.py`

**职责**：自定义 MongoDB CheckpointSaver。

**解决的问题**：
- LangGraph 默认 `MemorySaver` 在 Streamlit 重启后会丢失状态
- 自定义实现把 checkpoint 序列化后存入 MongoDB `langgraph_checkpoints` 集合
- 支持中断/恢复、跨进程状态保持

**核心方法**：
- `get_tuple(config)`: 读取最新 checkpoint
- `put(config, checkpoint, metadata, new_versions)`: 保存 checkpoint
- `delete_thread(thread_id)`: 清理指定任务 checkpoint

#### `mongodb_client.py`

**职责**：MongoDB 连接单例。

- 通过 `get_instance()` 获取单例
- 提供 `get_collection(name)` 访问集合
- 支持 `ping()` 检查连接

#### `logging_config.py`

**职责**：统一日志配置。

- 日志输出到控制台和 `logs/deepreview.log`
- `get_recent_logs(lines)` 供前端显示最近日志

---

### 3.3 `graph/` - LangGraph 工作流

#### `state.py`

**职责**：定义工作流状态。

核心字段：
- `topic`, `task_id`, `config`: 基础信息
- `strategy`, `sub_topics`, `max_papers`: 路由结果
- `retrieved_papers`, `search_queries`: 检索结果
- `analysis_results`, `current_paper_index`: 分析进度
- `final_markdown`, `citations`: 综述结果
- `current_agent`, `next_step`, `human_feedback`: 控制流
- `error_message`: 错误信息
- `progress`: 进度统计

#### `nodes.py`

**职责**：定义工作流节点。

节点列表：
- `router_node`: 调用路由 Agent
- `human_confirm_strategy_node`: 中断等待确认策略
- `retriever_node`: 检索论文，支持补充检索
- `human_confirm_papers_node`: 中断等待确认论文
- `analyzer_node`: 逐篇分析论文
- `human_confirm_analysis_node`: 中断等待确认分析
- `synthesizer_node`: 生成综述
- `human_confirm_draft_node`: 中断等待确认草稿
- `final_output_node`: 最终输出
- `error_handler_node`: 错误处理

#### `edges.py`

**职责**：定义节点间路由逻辑。

- `route_after_human_strategy`: 策略确认后路由
- `route_after_human_papers`: 论文确认后路由，支持“补充”
- `route_after_human_analysis`: 分析确认后路由
- `route_after_human_draft`: 草稿确认后路由
- `should_continue_analysis`: 分析循环是否继续
- `route_on_error`: 全局错误路由

#### `builder.py`

**职责**：构建并编译 LangGraph。

- 添加所有节点和边
- 使用 `MongoDBCheckpointSaver` 作为 checkpointer
- 返回可执行的 graph 对象

---

### 3.4 `frontend/` - Streamlit 前端

#### `app.py`

**职责**：Streamlit 主应用入口。

- 配置页面标题、布局
- 侧边栏导航：新建任务 / 任务进度 / 查看结果 / 历史记录
- 系统状态面板：MongoDB / DeepSeek / Embedding 配置检查
- 缓存 `ReviewExecutor` 实例

#### `_01_topic.py`

**职责**：新建任务页面。

- 输入研究主题
- 高级选项：策略、最大论文数、语言、深度分析
- 创建任务并跳转到进度页

#### `_02_progress.py`

**职责**：任务进度监控页面。

- 显示当前阶段、进度条、当前 Agent
- 显示检索策略、子主题、搜索查询语句
- 显示已检索论文列表
- 人工确认界面（按钮形式）
- 错误信息和运行日志查看器

#### `_03_result.py`

**职责**：结果查看页面。

- 显示综述报告 Markdown
- 显示字数、引用数
- 下载 Markdown 按钮
- 提交反馈

---

### 3.5 `tools/` - 工具层

#### `arxiv_search.py`

- 使用 `requests` 调用 ArXiv API
- 使用 `feedparser` 解析 Atom feed
- 支持按 ID 查询、PDF 下载
- 结果统一格式：`paper_id`, `title`, `authors`, `abstract`, `pdf_url`, `published_date`, `source`

#### `semantic_search.py`

- 调用 Semantic Scholar Graph API
- 支持 API Key 鉴权
- 无 API Key 时自动跳过（避免 403/429）
- 支持获取论文详情、被引用列表

#### `embedding.py`

- 封装百炼 Embedding API
- 提供 `embed_text(text)` 接口
- 默认维度 1024

#### `pdf_parser.py`

- 从 URL 下载 PDF 并解析全文
- 默认最多解析前 30 页
- 用于深度分析模式

---

## 4. 工作流说明

```
用户输入主题
    ↓
Router Agent 规划策略 → 中断：等待用户确认策略
    ↓ 用户确认
Retriever Agent 检索论文 → 中断：等待用户确认论文列表
    ↓ 用户确认
Analyzer Agent 逐篇分析论文
    ↓ 全部完成
Synthesizer Agent 生成综述草稿 → 中断：等待用户确认草稿
    ↓ 用户确认
Final Output 输出最终 Markdown
```

每次中断时，LangGraph 都会把当前状态写入 MongoDB checkpoint。用户刷新页面或 Streamlit 重启后，可以从 checkpoint 恢复并继续。

---

## 5. 运行方式

### 5.1 环境变量

复制 `.env.example` 为 `.env`，填写：

```bash
MONGODB_URI=your_mongodb_uri
DEEPSEEK_API_KEY=your_deepseek_key
BAILIAN_API_KEY=your_bailian_key
SEMANTIC_SCHOLAR_API_KEY=optional
```

### 5.2 启动

```bash
uv run streamlit run frontend/app.py
```

或：

```bash
.venv/bin/streamlit run frontend/app.py
```

### 5.4 Docker 部署

项目已提供 `Dockerfile` 和 `docker-compose.yml`，方便打包和部署。

#### 前置条件

- 安装 [Docker](https://docs.docker.com/get-docker/)
- 安装 [Docker Compose](https://docs.docker.com/compose/install/)（通常 Docker Desktop 已包含）
- 准备好 `.env` 文件（见 5.1）

#### 使用 Docker Compose（推荐）

```bash
# 构建镜像并启动
docker-compose up -d --build

# 查看日志
docker-compose logs -f deepreview

# 停止
docker-compose down
```

启动后访问：`http://localhost:8501`

#### 使用 Dockerfile 手动构建

```bash
# 构建镜像
docker build -t deepreview .

# 运行容器
docker run -d \
  --name deepreview \
  -p 8501:8501 \
  --env-file .env \
  -v $(pwd)/logs:/app/logs \
  deepreview

# 查看日志
docker logs -f deepreview

# 停止
docker stop deepreview
docker rm deepreview
```

#### 常用 Docker 命令

| 命令 | 作用 |
|------|------|
| `docker ps` | 查看运行中的容器 |
| `docker images` | 查看本地镜像 |
| `docker logs 容器名` | 查看容器日志 |
| `docker exec -it 容器名 bash` | 进入容器内部 |
| `docker-compose up -d` | 后台启动所有服务 |
| `docker-compose down` | 停止并删除服务 |
| `docker-compose build` | 重新构建镜像 |

---

## 6. 关键设计决策

| 决策 | 说明 |
|------|------|
| MongoDB Checkpoint | 解决 Streamlit 重启丢失状态的问题 |
| 英文子主题 | ArXiv / Semantic Scholar 对英文查询支持更好，中文主题会自动翻译 |
| 按钮式确认 | 比文本输入更直观，减少用户误操作 |
| 默认不解析 PDF | 加快分析速度，需要全文时再勾选深度分析 |
| 自动 fallback | 关键词/向量结果不足时自动互相补充 |
| 状态同步优化 | 等待阶段不再频繁读取图状态，降低前端延迟 |

---

## 7. 常见问题

**Q: 为什么检索到的论文比设置的 max_papers 少？**
A: 实际数量受 ArXiv 数据库限制；系统会尽量按设置搜索，并对结果去重。

**Q: 刷新页面后任务还在吗？**
A: 在。任务元数据和图状态都持久化到 MongoDB。

**Q: Semantic Scholar 为什么没有结果？**
A: 如果没有配置有效 API Key，系统会自动跳过 Semantic Scholar。

**Q: 如何补充检索特定方向的论文？**
A: 在论文确认阶段点击“补充检索”，输入关键词如 `transformer`。

---

## 8. 后续可优化方向

- 接入更多数据源（Google Scholar、PubMed 等）
- 支持 PDF 上传后本地分析
- 综述风格模板化（学术/商业/科普）
- 多语言输出优化
- 任务队列与异步执行
- 更细粒度的补充检索（按子主题补充）
