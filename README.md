# GoodMind

基于 LangGraph 的通用多模型研究管线。通过 meta-planner 动态规划研究视角，标签系统自动匹配最佳模型，生成 schema 校验的结构化研究报告。

## 核心特性

- **动态视角规划** — meta-planner 根据 topic 自动生成 3-6 个研究视角，无需硬编码
- **标签匹配选模型** — providers.json 声明能力标签，系统按需求自动匹配
- **程序化 finalizer** — draft 内容代码直填 JSON，LLM 只生成短元数据，杜绝内容压缩
- **正文原生证据融合** — finalizer 对缺少正文引用的章节做局部重写，把 `[E###]` 写入论证句，而不是追加尾注
- **RunnableConfig 注入** — 标准 LangGraph 模式，graph 构建一次可复用
- **Send 并行容错** — LangGraph Send API 实现并行，每个视角独立 checkpoint，单个失败不影响其他
- **多层质量门控** — report 质量门 + draft 预检 + verify ReAct agent + chain_check + coverage_audit
- **经验驱动优化** — 记录每次 run 结果，自动推导动态规则（provider 可靠性惩罚、evidence 阈值）
- **断点恢复** — `--resume` 从任意阶段继续，跳过已完成的昂贵 LLM 调用

## 快速开始

```bash
python -m venv .venv
source .venv/Scripts/activate   # Windows Git Bash
pip install -r requirements.txt
cp .env.example .env            # 编辑 API key
```

`.env` 必填（仅 GPT 必需，其余可选）：
```ini
OPENAI_API_KEY=sk-xxx
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_CHAT_MODEL_ID=gpt-4o
```


搜索适配器（至少配一个）：
```ini
BING_API_KEY=xxx          # 或
SEARCH_ENDPOINT=xxx       # 或复用 GROK_API_KEY
```

### 新开研究方向（完整流程）

```bash
# 1. 交互式对话配置 — 通过多轮对话理解研究方向，自动生成 project.yaml
python configure.py
python configure.py --reset  # 从零开始（覆盖现有配置）

# 2. 种子知识库 — 从 project.yaml 提取关键词自动搜索入库
python ingest.py --seed              # 默认 top_k=10
python ingest.py --seed --top-k 15   # 更多结果

# 3. （可选）手动补充领域知识
python ingest.py --search "具体论文或技术关键词"
python ingest.py --text "任意文本内容"
python ingest.py --file notes.md
python ingest.py --dir ./papers/

# 4. 运行管线
python main.py
```

切换到已有方向（多项目支持）：
```bash
python workspace.py list              # 查看所有项目
python workspace.py switch <name>     # 切换活跃项目（自动切 project.yaml + 知识库）
python workspace.py create <name>     # 创建新项目
```

Prompt 模板在 `prompts.yaml`（基础设施），换研究方向时**无需修改**。领域配置全在 `project.yaml`。

### 运行

```bash
python main.py                                              # 完整管线
python main.py --resume                                     # 从最新 run 的 depth_gate 恢复
python main.py --resume run-xxx --from finalize              # 指定 run + 起始节点
```

可恢复节点：`report_depth_gate` `memory` `deep_analysis` `draft` `self_refine` `verify` `chain_check` `reviews` `finalize` `coverage_audit` `markdown`

### API 模式

```bash
python server.py              # FastAPI, http://localhost:8000/docs
```

## Pipeline 流程

```
START → meta_planner (动态规划 N 个研究视角 + M 个评审角度)
      → [Send ×N] generate_query (每个视角独立实例, 独立 checkpoint)
      → search (多适配器并行搜索 + RRF 融合)
      → url_verify (可达性 + 内容提取 + 来源分级 + RAG 入库)
      → [Send ×N] write_report (每个视角独立撰写, 含 RAG 增强检索)
      → depth_gate ─┬→ augment (薄弱报告增强, 可循环)
                    └→ memory (证据合并 + RAG upsert)
      → deep_analysis (交叉对比 + 矛盾检测 + 证据分配表)
      → draft → draft_gate ─┬→ retry (字数/引用/章节不达标, 最多1次)
                            └→ self_refine (8 条检查清单)
      → verify (ReAct agent + evidence 工具, 逐条声明核查)
      → chain_check (推理链完整性 DAG 验证)
      → [Send ×M] run_review (每个评审角度独立实例)
      → review_sync → finalize (程序化 content 填充 + 章节级证据融合 + LLM 短元数据)
      → coverage_audit (引用覆盖率 + 正文原生引用审计 + NLI 相关性)
      → markdown → END
```

Send 并行：某个视角失败只需重试该实例。draft_gate 预检不合格自动打回修补（附失败原因），不浪费 self_refine token。每次 run 结束后自动 trace 分析，对比历史均值输出改进建议。

## Provider 能力匹配系统

`providers.json` 定义模型及其 8 维能力评分（0-100）：

```json
{
  "models": {
    "gpt": {"backend": "openai", "context_window": 128000},
    "claude": {"backend": "anthropic", "context_window": 200000},
    "gemini": {"backend": "openai", "context_window": 1000000}
  },
  "capability_rankings": {
    "reasoning": [
      {"model": "claude_thinking", "score": 98},
      {"model": "claude", "score": 95},
      {"model": "gpt", "score": 90}
    ],
    "structured_output": [{"model": "gpt", "score": 95}],
    "speed": [{"model": "gpt_nano", "score": 100}],
    "long_context": [{"model": "gemini", "score": 100}],
    "creativity": [{"model": "claude", "score": 95}],
    "cost_efficiency": [{"model": "gpt_nano", "score": 100}],
    "realtime": [{"model": "grok", "score": 100}],
    "grounding": [{"model": "gemini_search", "score": 100}]
  },
  "stage_requirements": {
    "meta_planner": {"reasoning": 0.7, "structured_output": 0.2, "creativity": 0.1},
    "verify": {"reasoning": 0.5, "structured_output": 0.4, "speed": 0.1}
  }
}
```

**8 维能力指标**：
- `reasoning` — 深度推理、逻辑链、矛盾检测
- `structured_output` — JSON schema 遵守、格式稳定性
- `speed` — 响应速度、吞吐量
- `long_context` — 长文本处理能力
- `creativity` — 综合创新、视角多样性
- `cost_efficiency` — 性价比
- `realtime` — 实时信息获取能力
- `grounding` — 事实准确性、引用质量

**自动匹配逻辑**：
1. 每个 stage 声明需求权重（如 verify: reasoning 0.5 + structured_output 0.4）
2. 系统计算每个模型的加权得分：`score = Σ(capability_score × weight)`
3. 自动选择得分最高的可用模型
4. meta_planner 可为每个视角指定不同需求，系统自动分配最优模型

**动态可靠性调整**：
- 每次运行记录模型成功/失败
- 连续失败 → 临时降低可靠性权重
- 网络恢复后手动重置：修改 `providers.json` 中的 `_reliability` 字段

## 推理链与引用平衡

draft 阶段强制要求**推理链与引用的平衡**：

- **引用要求**：每节 ≥4 个 [E###]，全文 ≥15 个唯一引用
- **推理要求**：每 3 个引用必须包含 ≥1 个推理链
- **正文原生引用要求**：最终主章节必须在 `final_plan.sections[].content` 的正文论证句中自然出现 `[E###]`
- **推理链类型**：
  - 交叉引用："[E001] 显示 X，而 [E005] 证明 Y，表明 Z..."
  - 因果推断："因为 [E012] 确立 A，且 [E018] 显示 B 导致 C，可推断..."
  - 对比综合："对比 [E003] 的方法与 [E009] 的结果，揭示..."
  - 矛盾调和："虽然 [E007] 声称 X，但 [E015] 提供反证，可通过...调和"

**质量标准**：10 个引用无推理 < 5 个引用有深度综合

## 正文原生证据引用

`final_plan.sections[].key_findings` 仍保留为结构化摘要和索引，但不再作为章节正文证据通过条件。最终章节的证据引用必须写入 `content` 的自然论证句，例如“由于某来源显示了关键约束，因此该方案应优先采用保守路径 [E012]”。

finalizer 会为缺少正文引用或引用过弱的章节构建候选证据包，结合 evidence_table、deep_analysis、perspective reports、review 批评点做一次章节级局部重写。重写只改章节正文，不改标题和章节意图；如果重写失败，系统保留原章节并让 `coverage_audit` 暴露 blocker，而不是追加 `Section evidence:` 尾注伪通过。

`coverage_audit.final_plan_section_quality` 会区分：

- `native_content_citation_count`：正文 `content` 中的原生 `[E###]` 引用
- `summary_citation_count`：`key_findings`、`Section evidence:` 等摘要或后补引用
- `auto_only_section_count`：只有摘要/后补引用、没有正文原生引用的章节数

每个最终章节至少需要 1 个正文原生 `[E###]`；800 字以上章节目标至少 2 个。低于目标会记录 warning，完全缺少正文原生引用会阻止收敛。

## 视角规划原则

meta_planner 遵循**独立性 + 覆盖面**双重约束：

**独立性**：
- 视角间搜索关键词重叠 <30%
- 避免引用相同论文集
- 每个视角自包含，不依赖其他视角结果

**覆盖面**：
- 覆盖主题的**实际存在且重要**的维度
- 不强行套用通用分类（理论/实践、学术/工业）
- 只创建能通过网络搜索找到足够证据的视角
- 规划前自问："读完所有报告能否理解关键方面？"

## 关键文件

| 文件 | 职责 |
|------|------|
| `providers.json` | 模型定义 + 8 维能力评分 + stage 需求权重 |
| `project.yaml` | 研究领域配置（topic, constraints, roles, specs） |
| `prompts.yaml` | 所有 prompt 模板（基础设施，换方向不用改） |
| `src/graph.py` | StateGraph + Send fan-out + Annotated reducer |
| `src/models.py` | Pydantic v2 输出 schema（`ResearchPlan`） |
| `src/agents/meta_planner.py` | 动态视角规划 + 标签需求声明 |
| `src/agents/researcher.py` | Send worker: `generate_query_node` + `write_report_node`（单视角） |
| `src/agents/finalizer.py` | 程序化 draft→JSON + 章节级正文证据融合 + LLM 短元数据 |
| `src/agents/providers.py` | ProviderRegistry + 标签匹配（含经验可靠性惩罚） |
| `src/agents/verifier.py` | ReAct agent + evidence 工具逐条核查 |
| `src/nodes/draft_gate.py` | draft 程序化预检（字数/引用/章节），不合格打回修补 |
| `src/nodes/coverage_audit.py` | evidence 利用率、引用相关性、final_plan 章节正文引用审计 |
| `src/experience.py` | 经验存储 + trace 分析 + 动态规则推导 |
| `src/policy.py` | 策略运行时：硬规则 / 软规则 / 经验动态规则 |
| `src/context.py` | 上下文预算管理（token 估算 + evidence 裁剪） |
| `src/tools/` | Agent 工具：search_web, query_rag, verify_url, evidence 查询 |

## RAG 增强

Pipeline 内置 5 层 RAG 增强，每次检索自动执行完整流程：

```
query → HyDE(生成伪答案文档) + expand(5个变体)  ← 并行，1个round trip
      → 多路检索合并去重
      → context window(取相邻 chunk 保留上下文)
      → cross-encoder rerank
      → GPT compress 为聚焦摘要
```

| 层 | 功能 | 触发时机 |
|----|------|---------|
| 存入摘要 | 长文本 GPT 压缩为密集摘要后入库（500 词） | url_verify / memory / ingest |
| HyDE | 生成假设答案段落（300-400 词），用其 embedding 检索 | report / memory |
| 查询扩展 | 单条 query → 5 个多角度变体 → 分别检索 | report / memory |
| 上下文增强 | 命中 chunk 前后相邻块一起返回，保留论证连贯性 | report / memory |
| 结果压缩 | 多条 hits → GPT 合并为聚焦摘要（800 词） | report / memory |

**优化配置**（针对 GPT-5.4-nano 等快速模型）：
- Chunk 大小：1500 字符（overlap 200）
- 并发度：20 个并行摘要任务
- 输出长度：摘要 500 词、HyDE 300-400 词、压缩 800 词

知识库管理：
```bash
python ingest.py --seed                    # 从 project.yaml 自动提取种子查询
python ingest.py --search "关键词"          # 搜索导入
python ingest.py --text "任意文本"          # 手动导入
python ingest.py --query "查询" --top-k 5  # 检索测试
python ingest.py --stats                   # 统计
```

## License

MIT
