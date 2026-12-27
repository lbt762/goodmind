# GoodMind

GoodMind 是一个基于 LangGraph 的多智能体研究管线。可使用本地研究工作台，或通过 `main.py` 运行 CLI。`configure.py` 用于交互配置，`ingest.py` 用于摄取资料。

第一次使用可以直接运行[离线 Agent 示例](#离线运行研究-agent-示例)。它用一份虚构的图书馆试点记录演示 Agent 何时展开原文、如何留下引用，以及研究结果如何写入工作区。

核心状态是一块共享 workspace 黑板：agent 读取同一份 `WorkspaceState`，通过 `WorkspacePatch` 写入结构化成果、章节、证据链接、问题和待办。补丁统一交给 reducer 应用，并由 workspace store 持久化。

## 快速开始

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
```

按需编辑 `.env`、`providers.json`、`prompts.yaml` 和 `project.yaml`。不要把 API key、模型凭据或本机绝对路径写进源码。

运行真实研究任务时，例如使用 OpenAI，在 `.env` 填入 `OPENAI_API_KEY` 和账户可用的 `OPENAI_CHAT_MODEL_ID`。连接官方服务时保留 `OPENAI_BASE_URL` 的注释。先运行 `configure.py` 配置研究问题，再用 `main.py` 执行。模型和搜索服务可能计费。

### 离线运行研究 Agent 示例

使用 Python 3.12。安装上面的核心依赖后，在仓库根目录执行：

```powershell
.\.venv\Scripts\python.exe -m examples.research_agent
```

在 Linux 或 macOS 上，激活虚拟环境后运行 `python -m examples.research_agent`。

示例通过 LangGraph 调度实际的 ReAct 研究节点。固定的模型响应依次触发工作区检索、原文读取和带引用的结论提交，再从 SQLite 读取持久化结果。示例材料是虚构的图书馆试点记录，运行无需 `.env`、API 密钥、联网搜索或模型下载。要保存 Markdown，追加 `--output example-report.md`。

```mermaid
flowchart LR
    A[任务与证据索引] --> B[检索共享工作区]
    B --> C[按疑点展开原文]
    C --> D[提交带来源编号的结论]
    D --> E[写入 SQLite 工作区]
```

## 本地研究工作台

在根目录执行以下命令。前端构建需要 Node.js 20.19+ 或 22.12+。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-web.txt
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
.\.venv\Scripts\python.exe -m uvicorn web:app --host 127.0.0.1 --port 8765
```

打开 [研究工作台](http://127.0.0.1:8765)。输入问题后即可查看阶段进度。工作台使用当前项目的模型、搜索和存储配置。完成后可查看 Markdown 目录、跳转来源、复制全文或下载报告。网页会显示最新一次运行，报告和日志保存在该运行的目录下。刷新页面可以接回当前运行，重启服务后可从运行目录打开已有报告。

工作台采用 React、Vite 和 FastAPI。运行中轮询轻量状态，报告产出后单独读取 Markdown。浏览器用 Web Worker 解析正文，并延迟绘制屏幕之外的段落。

前端开发时，保持上述 Python 服务运行，在另一个终端使用 `npm.cmd --prefix frontend run dev`，打开 Vite 输出的地址。

## 常用命令

```powershell
# 交互生成或更新 project.yaml
.\.venv\Scripts\python.exe configure.py
.\.venv\Scripts\python.exe configure.py --reset

# 摄取搜索、文本或文件资料
.\.venv\Scripts\python.exe ingest.py --seed
.\.venv\Scripts\python.exe ingest.py --search "关键词"
.\.venv\Scripts\python.exe ingest.py --file notes.md
.\.venv\Scripts\python.exe ingest.py --dir .\papers

# 运行或恢复研究管线
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe main.py --resume
.\.venv\Scripts\python.exe main.py --resume run-xxxx
```

### 文档清洗与去重

本地导入与网页搜索在入库前清洗正文。PDF 利用页面坐标移除重复页眉页脚和边缘页码，按栏恢复常见双栏版式，并修复跨行断词。PDF、网页和 CSV 的表格以 Markdown 保存，长表按完整数据行切块，每块重复表头和可识别的表题。网页会过滤导航、页脚、Cookie 横幅和常见版权模板，保留图注和图片替代文本。数值统一书写格式，例如将 `10ms` 写作 `10 ms`、`25℃` 写作 `25 °C`，保留原有数值。

可选的图片 OCR 使用本机 `tesseract` 命令，适用于扫描 PDF、PDF 中的栅格图以及部分网页正文图片。安装 OCR 引擎并将其加入 `PATH` 后即可使用。中英文混排可将环境变量 `DOCUMENT_OCR_LANGUAGES` 设为 `chi_sim+eng`，同时安装对应语言数据。OCR 提取图中文字，例如图例和坐标轴标签。联网 PDF 仍提取前 10 页。

去重在切块之前执行，使用清洗后的正文计算指纹，识别改名文件和不同 URL 的近重复内容。相近正文的数字或单位有变化时会通过近重复检查。指纹随入库记录保存，后续运行可继续使用。已有索引中的历史记录需要重新构建索引才能应用新规则。

### 语义切块

本地正文和网页证据使用同一切块器。Markdown 标题是明确边界，块内保留标题层级。正文先按段落组织，长段落再按句子聚合成较小的单元。切块复用检索的 BGE-M3 模型比较相邻单元的余弦相似度，检测到主题转换时允许提前切分。正文仍有 1500 字符预算，同一主题只因长度切分时才携带最多 200 字符的完整单元作为重叠。模型不可用时，依据原有结构和长度切分。网页将清洗后的原文块和来源一起入库。

### 运行故障恢复

CLI 默认关闭私有思维链和 thinking 专用模型，并为 provider、stage 和报告
worker 设置总墙钟超时；单个 provider 失败会记录并尝试有限的 fallback，搜索、
RAG 和本地向量记忆属于可选增强层。需要验证某个 endpoint 的 thinking 能力时，
可在当前 PowerShell 会话显式设置 `MULTAGENT_ENABLE_THINKING=1` 或
`MULTAGENT_ENABLE_PRIVATE_COT=1`。

异常不会再让整个进程无提示退出：已开始的运行会保存到 `runs/`，终端输出会给出
对应的 `--resume run-...` 命令。若项目启用了本地主资料要求（例如 routeaudit），
先导入至少一个本地一手文件，再运行管线：

```powershell
.\.venv\Scripts\python.exe ingest.py --file .\your-primary-source.pdf
.\.venv\Scripts\python.exe main.py
```

质量门禁失败会保留候选结果和阻塞原因，不会把不完整报告伪装成最终方案。

项目切换：

```powershell
.\.venv\Scripts\python.exe workspace.py list
.\.venv\Scripts\python.exe workspace.py create <name>
.\.venv\Scripts\python.exe workspace.py switch <name>
```

## 架构概览

- `main.py`：CLI 管线入口，创建 container、logger、初始 workspace，并流式执行 LangGraph。
- `src/graph.py`：只负责图编排、节点连接和兼容别名。
- `src/orchestration/registry.py`：声明扁平 stage 规格，减少重复节点包装代码。
- `src/orchestration/runner.py`：把旧式 flat node 包成 workspace node。
- `src/workspace/state.py`：定义 `WorkspaceState`、`WorkspacePatch` 和初始状态。
- `src/workspace/reducer.py`：统一应用 workspace patch，处理 revision、冲突和 patch history。
- `src/workspace/commit.py`：提交 agent 输出，管理 session、持久化、质量快照和写入 trace。
- `src/workspace/runtime.py`：workspace 到旧式节点输入的投影，以及 flat update 到 patch 的转换。
- `src/workspace/adapters.py`：兼容旧 `_workspace_patches` 和新 `patches` agent 返回协议。
- `src/workspace/blackboard.py`：workspace session、读写预算和黑板读写 API。
- `src/container.py`：根据 `STORAGE_BACKEND` 选择 file 或 PostgreSQL adapter。

agent 代码在 `src/agents/`，图节点在 `src/nodes/`，搜索、RAG、证据工具在 `src/tools/`，持久化端口在 `src/ports/`，具体 adapter 在 `src/adapters/`。

## Workspace 黑板

黑板不是 UI 组件，而是运行时共享状态。它包含：

- `queries`：研究问题和搜索意图。
- `artifacts`：报告、草稿、评审、验证结果、最终方案等成果。
- `sections`：最终文档章节。
- `evidence_links`：正文论证和证据的结构化链接。
- `issues`：证据缺口、验证失败、覆盖不足等问题。
- `work_items`：controller 可调度的后续工作。
- `patch_history`：当前快照携带的最近 64 条补丁结果。完整写入事件仍在工作区事件表。

新 agent 推荐直接返回：

```python
{"patches": [workspace_patch]}
```

旧代码仍可返回 `_workspace_patches`，但新功能应使用 `patches`。

### 研究 Agent 的 ReAct 模式

新 CLI 运行默认启用 ReAct 研究。Controller 派发任务后，研究 Agent 按需查黑板、检索和读取原文，提交结果后交回质量门。`research_react.enabled: false` 可在项目配置中切回原有阶段，`allow_public_network: false` 可关闭研究任务的公网工具。 [接入设计与预算配置](docs/RESEARCH_REACT_DESIGN.md)

用 `python scripts/archive_workspace_run.py <run_id>` 预览已完成运行的中间检查点归档。`--apply` 生成并校验压缩包，`--prune` 与 `--apply` 一起使用时移除已核验备份的中间文件。`--minimum-days` 可限定只处理指定天数前的文件。

## 存储后端

默认 file 后端会使用本地文件、SQLite 和 ChromaDB：

```powershell
$env:STORAGE_BACKEND = "file"
```

本地增强检索融合稠密向量、BM25 和 BGE-M3 稀疏向量，再由 ColBERT 重排。派生索引会自动补建，也可以用 `python ingest.py --index-hybrid` 为当前项目一次性建好。

PostgreSQL 后端用于多用户和 pgvector 场景：

```powershell
$env:STORAGE_BACKEND = "pg"
```

异步运行时应使用 `await src.container.build_async(user_id)` 构建 container；同步 `build()` 只适合没有运行中 event loop 的代码路径。

## 测试

安装核心依赖后，从仓库根目录运行与 CI 一致的离线检查：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-web.txt -r requirements-dev.txt
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m pytest -q
```

联网搜索检查依赖本地搜索配置，可单独运行 `python tests/test_search.py`。测试和提交约定见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 复跑检索评测

公开评测包含 12 个原创虚构片段和 4 条中英文标注查询。运行时在临时目录建索引，比较纯向量、混合召回及两种 ColBERT 重排组合。首次需要缓存 BGE-M3 权重和两种检索头，模型文件不会随仓库分发。

```powershell
.\.venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-m3')"
.\.venv\Scripts\python.exe tests/benchmark_rag.py --public-example
```

评测输出为 `data/evaluations/public-example-rag-hybrid.json`，含每条查询的排序、召回率与 nDCG，以及模型版本和语料哈希。这组小样本用于验证评测流程。

## 运行数据

以下内容是本地运行态，通常不提交：

- `data/`
- `projects/`
- `runs/`
- `.tmp-test-*`
- `workspace.json`
- `experience.json`
- `final_plan.md`
- `final_plan.json`

提交前请检查 `git status --short`，确保只包含源码、测试和文档改动。

## 许可证

GoodMind 代码和随仓库提供的原创示例采用 [MIT 许可证](LICENSE)。发布候选包的构建与验收见 [RELEASE.md](RELEASE.md)。
