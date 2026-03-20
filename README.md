<<<<<<< HEAD
# Multi-Agent Research Planner

基于 LangGraph 的多模型协作研究管线。编排 GPT、Gemini、Claude、Grok 四个 LLM，经过查询、搜索、验证、报告、分析、规划、评审等阶段，生成 schema 校验的结构化研究报告。支持 CLI 和 HTTP API（FastAPI）两种运行模式。

## 快速开始

### 1. 安装依赖

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

### 2. 配置 API

```bash
cp .env.example .env
```

必填：
```ini
OPENAI_API_KEY=sk-xxx
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_CHAT_MODEL_ID=gpt-4o
```

选填（不配置则回退到 GPT）：
```ini
GEMINI_API_KEY=xxx
GEMINI_BASE_URL=https://your-gemini-proxy/v1
GEMINI_MODEL_ID=gemini-2.5-flash

CLAUDE_API_KEY=xxx
CLAUDE_BASE_URL=https://your-claude-endpoint
CLAUDE_MODEL=claude-opus-4-6

GROK_API_KEY=xxx
GROK_BASE_URL=https://api.x.ai/v1
GROK_MODEL_ID=grok-3
```

搜索适配器（至少配一个，Semantic Scholar 始终启用）：
```ini
BING_API_KEY=xxx
# 或
SEARCH_ENDPOINT=https://your-search-api/search
# 或 Grok 搜索（复用 GROK_API_KEY）
# 可选：Semantic Scholar 高配额
S2_API_KEY=xxx
```

### 3. 配置研究方向 + 种子知识

```bash
python configure.py          # 交互式对话配置（推荐）
python configure.py --reset  # 从零开始新方向
```

配置器通过多轮对话理解你的研究方向，自动生成 `project.yaml`（领域配置）。
保存后会提示是否自动种子知识库（推荐首次执行时选 y）。

**首次使用的完整流程：**

```
configure.py (对话 → 生成 project.yaml)
     ↓
  保存后自动提示: "Seed knowledge base now? (y/n)"
     ↓ y
  ingest.py --seed (从 project.yaml 提取关键词 → 批量搜索 → GPT 摘要 → 验证 → 入库)
     ↓
  main.py (运行管线，report agent 可检索到种子知识)
```

也可以手动分步执行：
```bash
python configure.py          # 1. 生成配置
python ingest.py --seed      # 2. 种子知识库（自动从 project.yaml 提取查询词）
python main.py               # 3. 运行管线
```

Prompt 模板存放在 `prompts.yaml`（基础设施），换研究方向时无需修改。

### 4. 运行

**CLI 模式**（交互式，本地执行）：
```bash
python main.py
python main.py --rerun engineering_report,trend_report --from-run run-20250317-001  # 选择性重跑
```

**API 模式**（HTTP + WebSocket，适合前端对接）：
```bash
python server.py                    # 默认 0.0.0.0:8000
python server.py --port 9000        # 自定义端口
python server.py --host 127.0.0.1   # 仅本地
```

API 文档自动生成：`http://localhost:8000/docs`（Swagger UI）

输出文件在 `runs/<run-id>/` 目录下，最终文档为 `final_plan.md`。

### 5. 知识库（RAG）

Pipeline 内置持久化 RAG 记忆（ChromaDB + BGE-M3），支持跨 run 知识积累。

```bash
# 自动种子（从 project.yaml 提取 topic/guidance/perspective/focus/direction）
python ingest.py --seed              # 默认 top_k=10
python ingest.py --seed --top-k 15   # 更多结果

# 手动搜索导入（自动验证 URL + 提取内容 + GPT 摘要 + 来源分级）
python ingest.py --search "knowledge graph construction"
python ingest.py --search "多模态大模型" --top-k 20

# 手动导入
python ingest.py --text "任意文本内容"
python ingest.py --file notes.md
python ingest.py --dir ./papers/

# 查询与管理
python ingest.py --query "关键词" --top-k 5
python ingest.py --stats
python ingest.py --clear
```

**种子查询来源**（`--seed` 自动提取）：

| 来源 | project.yaml 字段 | 说明 |
|------|-------------------|------|
| 研究主题 | `topic` | 核心查询 |
| 搜索指导词 | `query_guidance` | 领域关键词 |
| 搜索增强模板 | `search.enrichment_queries` | 预配置的补充查询 |
| 4 组研究视角 | `roles.*.query_perspective` | 工程/产品/趋势/风险维度 |
| 4 组报告焦点 | `roles.*.brief_focus` | 报告深入方向 |
| 研究方向目标 | `directions.*.objective` | 方向性聚焦 |

首次运行会自动下载 BGE-M3 模型（~2.2GB），后续使用会缓存。

## Pipeline 流程

```
阶段1: 查询生成 (4路并行, 每路生成 3 条精准查询)
├── engineering_query  [Claude]   → 工程视角: 论文/基准/系统 + 对比 + 部署
├── product_query      [Gemini]   → 产品视角: 用户体验/市场/竞品
├── trend_query        [Grok]     → 趋势视角: 前沿架构/新兴技术
└── risk_query         [GPT]      → 风险视角: 故障模式/合规/安全
        ↓ (最多 13-17 条去重查询)
阶段2: 搜索 + 验证
├── search             [Grok + DuckDuckGo + Semantic Scholar + Bing + HTTP]
│   → 多适配器并行搜索, RRF 融合去重
└── url_verify
    → HTTP 可达性 + 内容提取 (HTML/PDF) + 来源分级
    → 验证后 GPT 摘要 → 写入 RAG (pipeline collection, URL hash 去重)
        ↓
阶段3: 报告撰写 (4路并行)
├── engineering_report [Claude+web_search]  ← 增强 RAG 检索 (查询扩展 + 结果压缩)
├── product_report     [Gemini]             ← 增强 RAG 检索
├── trend_report       [Grok]               ← 增强 RAG 检索
└── risk_report        [GPT]                ← 增强 RAG 检索
        ↓
阶段4: 深度分析
├── report_depth_gate  → 检测薄弱报告 (词数/证据/引用), 触发增强
├── memory             → 报告 GPT 摘要 → 合并 + 验证 + 写入 RAG (scope 分级)
└── deep_analysis      [Claude思考]
    → 交叉对比 / 矛盾检测 / 证据分配表
        ↓
阶段5: 草稿 + 自我改进
├── draft              [Claude]  ← RAG: 增强检索 (查询扩展 + 压缩)
└── self_refine        [GPT]
    → 8条检查清单 (证据去重/引用密度/深度检查...)
        ↓
阶段6: 验证 + 推理链检查
├── verify             [GPT]
│   → 逐条声明 vs 证据表交叉核查 (SUPPORTED/PARTIAL/UNSUPPORTED/FABRICATED)
└── chain_check        → DAG 推理链完整性验证 (无依据声明/伪修复/覆盖率)
        ↓
阶段7: 评审 (2路并行)
├── review_technical   [Claude思考]  → 反例/过度声明
└── review_product     [Gemini]      → 证据完整性/可行性
        ↓
阶段8: 最终输出
├── finalize           [Gemini]  → 结构化 JSON (Pydantic 校验)
├── coverage_audit     → 引用覆盖率 + NLI 相关性
└── markdown           [Gemini]  → 可跳转引用 + artifact 清理
```

### 搜索层

| 适配器 | 数据源 | 配置 |
|--------|--------|------|
| Grok | 全网搜索（新闻/博客/文档/论文） | `GROK_API_KEY` |
| DuckDuckGo | 通用网页搜索 | 免费，始终启用 |
| Semantic Scholar | 学术论文数据库 | 免费，始终启用 |
| Bing | 通用网页搜索 | `BING_API_KEY` |
| HTTP | 自定义搜索端点 | `SEARCH_ENDPOINT` |

### URL 验证 & 内容提取

每条搜索结果经过：
- **可达性检查**：HTTP 状态码验证
- **内容提取**：HTML 页面用 trafilatura 提取正文，PDF 用 pypdf 解析文本
- **标题匹配**：对比页面内容与搜索标题的一致性
- **来源分级**：academic / blog / semi-academic / other
- **可引用性判断**：可达 + 非纯博客 = 可引用
- **GPT 摘要**：长文本自动压缩为密集摘要后入库
- **RAG 入库**：摘要后写入 ChromaDB，URL hash 去重

### 模型分工

| 角色 | 默认模型 | 职责 |
|------|----------|------|
| engineering_query/report | Claude (+web_search) | 工程视角查询与报告 |
| product_query/report | Gemini | 产品视角查询与报告 |
| trend_query/report | Grok | 趋势视角查询与报告 |
| risk_query/report | GPT | 风险视角查询与报告 |
| deep_analysis | Claude (thinking) | 交叉分析、矛盾检测、证据分配 |
| planner (draft) | Claude | 草稿合成 |
| self_refiner | GPT | 自我改进 |
| verifier | GPT | 逐条声明验证 |
| technical_reviewer | Claude (thinking) | 技术评审 |
| product_reviewer | Gemini | 产品评审 |
| finalizer | Gemini | 草稿 → 结构化 JSON |
| markdown_writer | Gemini | JSON → Markdown 报告 |

### RAG 增强系统

Pipeline 内置三层 RAG 增强（GPT 驱动）：

| 层 | 功能 | 触发时机 |
|----|------|---------|
| **存入摘要** | 长文本 GPT 压缩为密集摘要后再 embedding 入库 | url_verify / memory 节点 / ingest CLI |
| **查询扩展** | 单条检索 query → GPT 生成 3 个多角度变体 → 分别检索 → 合并去重 | report 节点 / memory 节点 |
| **结果压缩** | 检索到的多条 hits → GPT 合并为聚焦知识摘要 → 消除冗余 | report 节点 / memory 节点 |

### 记忆 Scope 分级

| Scope | 生命周期 | 写入来源 |
|-------|---------|---------|
| `run_local` | 仅当次运行 | 报告内容（memory 节点） |
| `cross_run` | 跨运行持久化 | 搜索证据（url_verify）、用户导入（ingest） |
| `global` | 全局共享 | 预留 |

### 搜索导入流程 (`ingest.py --search`)

```
关键词 → Grok/Semantic Scholar 搜索
    → URL 可达性检查
    → 内容提取 (HTML→trafilatura, PDF→pypdf)
    → 来源分级 (academic/blog/other)
    → GPT 摘要（长文本压缩为密集摘要）
    → ChromaDB 持久化 (URL hash 去重)
```

## HTTP API（server.py）

FastAPI 服务，提供与 CLI 完全相同的管线能力，适合前端或自动化对接。

### 核心端点

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/research` | 提交研究任务，返回 `run_id` |
| GET | `/api/research/{run_id}` | 查询任务状态和结果 |
| DELETE | `/api/research/{run_id}` | 删除运行数据 |
| GET | `/api/history` | 列出历史运行记录 |
| POST | `/api/rerun` | 从历史 run 选择性重跑指定报告 |
| WS | `/api/research/{run_id}/ws` | WebSocket 实时进度推送 |
| GET | `/api/health` | 健康检查 |

### 知识库端点

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/ingest/text` | 导入文本到知识库 |
| POST | `/api/ingest/file` | 导入文件到知识库 |
| POST | `/api/ingest/search` | 搜索并导入到知识库 |
| POST | `/api/memory/query` | 查询知识库 |
| GET | `/api/memory/stats` | 知识库统计 |

### WebSocket 事件

连接 `/api/research/{run_id}/ws` 后，实时接收：
```json
{"type": "node_complete", "node": "engineering_query", "label": "Engineering Query", "completed": 1, "total": 24}
{"type": "status", "status": "completed"}
```

## 推理链 & 质量保障

### DAG 推理链（ReasoningChain）

管线中每个 LLM 节点在执行时记录推理步骤（query → analyze → synthesize → validate → conclude），形成有向无环图。每一步包含：
- `step_id` / `parent_id`：步骤间依赖关系
- `evidence_ids`：该步骤引用的证据
- `status_hash`：SHA256 完整性校验

### 推理链检查（ChainChecker）

在 verify 之后、review 之前自动运行，检测：
- **无依据声明**：draft 中存在未被推理链覆盖的事实声明
- **伪修复**：推理链中有"修复"步骤但没有对应的问题步骤
- **证据覆盖率**：推理链引用的证据占总证据表的比例
- **缺失阶段**：是否有必需的管线阶段没有产生推理步骤

## 架构设计

### 节点工厂模式

Agent 节点通过 `src/agents/base.py` 中的工厂函数生成，消除重复代码：

```python
# 所有简单 agent 节点遵循统一模式:
# 加载 role config → 格式化 prompt → 调用 LLM → 提取文本 → 追踪 chain
verify_node = make_simple_node(
    role="verifier",
    prompt_name="verify",
    state_mapper=_state_mapper,
    output_key="verification_report",
    track_chain=True,
)
```

4 组研究节点（query × 4 + report × 4）从声明式配置表 `_PERSPECTIVES` 自动生成，新增研究视角只需加一行。

### 配置层次

| 层 | 文件 | 职责 |
|----|------|------|
| API 密钥 & 模型 ID | `.env` | LLM 连接信息 |
| 角色 → 模型映射 | `src/roles.py` | 哪个 provider 跑哪个角色 |
| 领域内容 + Prompt 模板 | `project.yaml` + `prompts.yaml` | 所有 prompt 的单一事实源 |
| 输出 schema | `src/models.py` | Pydantic v2 `ResearchPlan` |

## 项目结构

```
multagent/
├── main.py                 CLI 入口（流式输出 + checkpoint + --rerun）
├── server.py               HTTP API 入口（FastAPI + WebSocket）
├── configure.py            交互式 LLM 配置器（生成 project.yaml）
├── ingest.py               RAG 知识库工具（导入/搜索/查询/管理）
├── project.yaml            研究领域配置（角色 / spec / 搜索）
├── prompts.yaml            Prompt 模板（基础设施，换方向不用改）
├── .env                    API 密钥与模型配置（不入库）
│
├── src/
│   ├── graph.py            StateGraph 定义 + 节点编排（24 节点）
│   ├── models.py           Pydantic v2 输出 schema（ResearchPlan）
│   ├── roles.py            角色 → 模型映射
│   ├── config.py           环境变量 + 常量
│   ├── project.py          project.yaml + prompts.yaml 加载器
│   ├── utils.py            证据解析、ID 提取、build_messages、RRF 融合
│   ├── logger.py           RunLogger（runs/<id>/ 日志）
│   ├── memory.py           持久化 RAG 记忆（ChromaDB + BGE-M3, scope 分级）
│   ├── rag_enhance.py      RAG 增强层（GPT 摘要 / 查询扩展 / 结果压缩）
│   ├── output.py           Markdown 渲染 + 引用跳转 + artifact 清理
│   ├── reasoning_chain.py  DAG 推理链追踪（步骤/依赖/证据/哈希）
│   ├── chain_checker.py    推理链完整性验证（无依据声明/伪修复/覆盖率）
│   │
│   ├── nodes/              管线节点（非 LLM）
│   │   ├── search.py       搜索聚合 + 证据表构建（支持多查询展开）
│   │   ├── memory.py       证据合并 + URL 溯源验证（scope 标记）
│   │   ├── depth_gate.py   报告深度检查 + 条件增强 + 路由信号
│   │   └── coverage_audit.py  证据利用率 + NLI 引用相关性
│   │
│   ├── agents/             LLM 节点
│   │   ├── base.py         节点工厂（make_simple_node + role config 映射）
│   │   ├── providers.py    统一 LLM 构建器（GPT/Gemini/Claude/Grok）
│   │   ├── researcher.py   4 组查询 + 报告节点（数据驱动生成，含 RAG 增强检索）
│   │   ├── analyst.py      深度交叉分析
│   │   ├── planner.py      Draft 合成（含路由信号感知）
│   │   ├── refiner.py      Self-Refine
│   │   ├── verifier.py     Claim 验证
│   │   ├── url_verify.py   URL 验证 + 内容提取 + 来源分级 + GPT 摘要 + RAG 入库
│   │   ├── reviewer.py     对抗式双评审（工厂生成）
│   │   └── finalizer.py    结构化 JSON + Citation Gate + 引用修复
│   │
│   └── search/             搜索基础设施
│       ├── adapters.py     Bing / HTTP / Grok / DuckDuckGo / Semantic Scholar 适配器
│       └── rerank.py       RRF 融合 + 重排
│
├── data/                   RAG 持久化数据（不入库）
└── runs/                   运行输出（每次生成一个子目录）
```

## License

MIT
