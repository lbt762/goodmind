# 代码质量审查报告

## 审查范围

- 代码重复（DRY 原则违反）
- 过长函数/类（违反单一职责）
- 复杂度过高（圈复杂度 >10）
- 命名不清晰
- 魔法数字/字符串

---

## 发现的代码质量问题

### High 级别（3个）

#### 1. **圈复杂度过高：多个函数 >10**

**位置**:
- `src/output.py:103` - `plan_to_markdown_fallback()` - **CC=20**
- `src/chain_checker.py:72` - `check_chain()` - **CC=16**
- `src/agents/finalizer.py:376` - `_post_process()` - **CC=15**
- `src/search/adapters.py:247` - `parse_search_payload()` - **CC=14**
- `src/search/adapters.py:409` - `_parse_json_object()` - **CC=14**

**问题**:
圈复杂度（Cyclomatic Complexity）>10 表示函数分支过多，难以测试和维护。

**风险评估**:
- **影响**: 代码难以理解、测试覆盖困难、bug 隐藏深
- **可维护性**: 低
- **严重性**: High

**修复建议**:
```python
# 示例：将复杂函数拆分为多个小函数
def plan_to_markdown_fallback(plan):
    # CC=20 → 拆分为 5 个子函数，每个 CC≤5
    header = _build_header(plan)
    sections = _build_sections(plan)
    findings = _build_findings(plan)
    recommendations = _build_recommendations(plan)
    sources = _build_sources(plan)
    return "\n\n".join([header, sections, findings, recommendations, sources])
```

**优先级**: P1（影响可维护性，但不影响功能）

---

#### 2. **魔法数字：硬编码的阈值和限制**

**位置**: 遍布整个代码库

**问题**:
大量硬编码的数字，缺少语义化的常量名：

```python
# src/agents/finalizer.py
draft_summary = state["draft"][:800]  # 为什么是 800？
if len(meta.get("research_question", "")) < 20:  # 为什么是 20？
if len(meta.get("executive_summary", "")) < 200:  # 为什么是 200？

# src/adapters/file/experience.py
self.data["runs"] = self.data["runs"][-50:]  # 为什么保留 50 个？
if rq.get("word_count", 0) < 500:  # 为什么是 500？

# src/adapters/pg/db.py
"WITH (lists = 100)"  # 为什么是 100？
```

**风险评估**:
- **影响**: 难以调整参数、难以理解业务逻辑
- **可维护性**: 低
- **严重性**: High

**修复建议**:
```python
# 在文件顶部定义常量
DRAFT_SUMMARY_MAX_CHARS = 800
MIN_RESEARCH_QUESTION_CHARS = 20
MIN_EXECUTIVE_SUMMARY_CHARS = 200
MAX_RETAINED_RUNS = 50
MIN_REPORT_WORD_COUNT = 500
IVFFLAT_LISTS = 100  # pgvector index parameter

# 使用常量
draft_summary = state["draft"][:DRAFT_SUMMARY_MAX_CHARS]
if len(meta.get("research_question", "")) < MIN_RESEARCH_QUESTION_CHARS:
```

**优先级**: P1（影响可读性和可维护性）

---

#### 3. **文件过长：单一职责原则违反**

**位置**:
- `src/agents/providers.py` - **607 行**
- `src/agents/finalizer.py` - **472 行**
- `src/search/adapters.py` - **434 行**
- `src/agents/url_verify.py` - **372 行**
- `src/memory.py` - **371 行**

**问题**:
单个文件超过 300 行，通常意味着承担了多个职责。

**分析**:
- `providers.py`: 包含 15 个 builder 函数 + ProviderRegistry 类 + 配置解析
- `finalizer.py`: 包含 draft 解析 + JSON 生成 + 后处理 + 引用处理
- `adapters.py`: 包含 5 个搜索适配器 + 通用解析函数

**风险评估**:
- **影响**: 难以定位代码、修改影响范围大
- **可维护性**: 中
- **严重性**: High

**修复建议**:
```
src/agents/providers/
  ├── __init__.py
  ├── registry.py          # ProviderRegistry 类
  ├── builders.py          # 所有 _build_* 函数
  └── config.py            # 配置解析和验证

src/agents/finalizer/
  ├── __init__.py
  ├── parser.py            # draft 解析
  ├── metadata.py          # JSON 元数据生成
  ├── postprocess.py       # 后处理逻辑
  └── citations.py         # 引用处理
```

**优先级**: P2（重构成本高，但不影响功能）

---

### Medium 级别（2个）

#### 4. **代码重复：相似的错误处理模式**

**位置**: 多处

**问题**:
相同的 try-except 模式重复出现：

```python
# 模式 1: JSON 解析错误处理（重复 5+ 次）
try:
    result = json.loads(cleaned)
except json.JSONDecodeError as e:
    raise ValueError(f"XXX returned invalid JSON: {e}, content: {cleaned[:500]}")

# 模式 2: 文件操作错误处理（重复 3+ 次）
try:
    path.write_text(content, encoding="utf-8")
except OSError as e:
    print(f"[WARN] Failed to save {filename}: {e}")
```

**修复建议**:
```python
# src/utils.py
def safe_json_loads(text: str, context: str) -> dict:
    """Parse JSON with standardized error handling."""
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"{context} returned invalid JSON: {e}, content: {text[:500]}")

def safe_write_text(path: Path, content: str, context: str) -> None:
    """Write text file with standardized error handling."""
    try:
        path.write_text(content, encoding="utf-8")
    except OSError as e:
        print(f"[WARN] Failed to save {context}: {e}")
```

**优先级**: P2（改善代码复用，但不紧急）

---

#### 5. **命名不一致：缩写和全称混用**

**位置**: 多处

**问题**:
- `cfg` vs `config`
- `resp` vs `response`
- `msg` vs `message`
- `src` vs `source`
- `eid` vs `evidence_id`

**示例**:
```python
def _build_openai(cfg: dict[str, Any]) -> ChatOpenAI:  # cfg
    config_path = _resolve_config_path()  # config

async def search(self, query: str, top_k: int, client: httpx.AsyncClient):
    resp = await client.get(...)  # resp
    response = parse_search_payload(resp.json())  # response
```

**修复建议**:
统一使用全称（除非是公认的缩写如 `id`, `url`, `api`）：
- `cfg` → `config`
- `resp` → `response`
- `msg` → `message`
- `src` → `source`

**优先级**: P3（影响可读性，但不影响功能）

---

### Low 级别（1个）

#### 6. **缺少类型注解：部分函数参数无类型**

**位置**: 少数旧代码

**问题**:
```python
def _extract_text(resp):  # 缺少类型注解
    content = resp.content if hasattr(resp, "content") else str(resp)
```

**修复建议**:
```python
def _extract_text(resp: Any) -> str:
    content = resp.content if hasattr(resp, "content") else str(resp)
```

**优先级**: P3（改善类型安全，但不紧急）

---

## 修复优先级

| 问题 | 严重性 | 影响范围 | 优先级 |
|------|--------|----------|--------|
| 圈复杂度过高 | High | 可维护性 | **P1** |
| 魔法数字 | High | 可读性 | **P1** |
| 文件过长 | High | 可维护性 | P2 |
| 代码重复 | Medium | 复用性 | P2 |
| 命名不一致 | Medium | 可读性 | P3 |
| 缺少类型注解 | Low | 类型安全 | P3 |

---

## 修复总结

**必须修复（P1）**:
1. 提取魔法数字为命名常量（影响最大，成本最低）
2. 拆分高复杂度函数（CC >15 的函数优先）

**建议修复（P2）**:
3. 提取重复的错误处理模式
4. 拆分过长文件（重构成本高，可延后）

**可选修复（P3）**:
5. 统一命名风格
6. 补充类型注解

---

## 代码质量指标

**当前状态**:
- 平均文件长度: ~150 行 ✅
- 最长文件: 607 行 ⚠️
- 高复杂度函数: 5 个 (CC >15) ⚠️
- 魔法数字: 50+ 处 ❌
- 代码重复: 中等 ⚠️

**目标状态**:
- 最长文件: <400 行
- 高复杂度函数: 0 个 (CC >15)
- 魔法数字: 全部提取为常量
- 代码重复: 最小化
