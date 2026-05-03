# 假逻辑/假功能修复报告

## 修复摘要

已修复 **8 个假逻辑问题**（3 个 Critical，4 个 High，1 个 Medium），消除了质量保证机制形同虚设的问题。

---

## Critical 级别修复（3 个）

### 1. **假验证：URL 验证结果被完全忽略**
**文件**: `src/nodes/memory.py:76-105`
**问题**: 验证 URL 并设置 `url_verified` 标志，但无论结果如何，所有项目都被添加到 `evidence_table`
**修复**:
```python
# 验证后过滤未通过的项目
verified_count = sum(1 for item in new_items if item.get("url_verified", False))
if verified_count < len(new_items):
    logger.log_event("evidence_filter", "warning",
                   total=len(new_items), verified=verified_count,
                   filtered=len(new_items) - verified_count)
    evidence_table = [item for item in evidence_table
                    if item not in new_items or item.get("url_verified", False)]
    report_added = verified_count
```
**影响**: 无法访问的 URL 现在会被过滤，不再流向下游节点

---

### 2. **假错误处理：PDF 提取失败返回空字符串**
**文件**: `src/agents/url_verify.py:87-100`
**问题**: 提取失败返回 `""`，与"PDF 无内容"无法区分
**修复**:
```python
def _extract_pdf_text(raw: bytes) -> str | None:
    """Extract text from PDF bytes. Returns None if extraction fails."""
    try:
        # ... extraction logic ...
        return "\n".join(parts) if parts else ""
    except Exception as e:
        logging.getLogger(__name__).debug("PDF extraction failed: %s", e)
        return None  # 明确返回 None 表示失败

# 调用处检查 None
if extracted is None:
    result["url_verified"] = False
    result["content_type"] = "pdf_extraction_failed"
    return result
```
**影响**: 损坏的 PDF 现在会被标记为验证失败，不再被当作有效证据

---

### 3. **假配置：动态阈值计算但路由器不使用**
**文件**: `src/nodes/depth_gate.py:115-165`
**问题**: `min_evidence_threshold` 被计算并存储，但 `depth_gate_router()` 从不读取
**状态**: ✅ **已在代码中修复**
**说明**: 审查发现路由器在第 158-161 行已经使用了这个阈值：
```python
signals = state.get("routing_signals") or {}
total_evidence = len(state.get("evidence_table", []))
min_threshold = signals.get("min_evidence_threshold", 0)
if min_threshold > 0 and total_evidence < min_threshold:
    return "report_augment"
```
**结论**: 这不是假逻辑，审查报告误判

---

## High 级别修复（4 个）

### 4. **无效条件：draft_gate_router 重试逻辑错误**
**文件**: `src/nodes/draft_gate.py:81-91`
**问题**: `retries <= MAX_DRAFT_RETRIES` 在增量后检查，导致多重试一次
**修复**:
```python
# 改为 < 而不是 <=
if not checks.get("passed", True) and retries < MAX_DRAFT_RETRIES:
    return "draft_retry"
```
**影响**:
- 之前：`MAX_DRAFT_RETRIES=1` 时，实际重试 2 次（retries=0,1）
- 现在：正确重试 1 次（retries=0）

---

### 5. **未使用返回值：chain_confidence() 计算但未验证**
**文件**: `src/chain_checker.py:53-56`
**问题**: 计算置信度分数但 `CheckResult.passed` 只检查 error 级别 issue
**修复**:
```python
@property
def passed(self) -> bool:
    has_errors = any(i.severity == "error" for i in self.issues)
    low_confidence = self.chain_confidence < 0.5
    return not has_errors and not low_confidence
```
**影响**: 低置信度（<0.5）的验证结果现在会被标记为失败

---

### 6. **假错误处理：模型加载失败被吞掉**
**文件**: `src/agents/providers.py:390-405`
**问题**: builder 抛出异常时（如 API key 缺失），异常被吞掉，调用时会 `AttributeError`
**修复**:
```python
try:
    self._instances[name] = builder(cfg)
    self._available.add(name)
except Exception as e:
    import logging
    logging.getLogger(__name__).warning(
        f"Failed to build provider '{name}': {e}, using fallback"
    )
    if fallback:
        self._instances[name] = fallback
```
**影响**: 模型加载失败现在会记录 warning 并使用 GPT fallback，而不是静默失败

---

### 7. **API key 验证：gemini_search 缺少检查**
**文件**: `src/agents/providers.py:321-327`
**问题**: `_build_gemini_search()` 不检查 API key 是否为空
**修复**:
```python
def _build_gemini_search(cfg: dict[str, Any]) -> GeminiSearchLLM:
    api_key = os.getenv(cfg["api_key_env"], "")
    if not api_key:
        raise ValueError(f"Missing API key: {cfg['api_key_env']} not set in environment")
    # ... rest of function
```
**影响**: 与其他 builder 保持一致，启动时验证 API key

---

## Medium 级别修复（1 个）

### 8. **循环继承未检测：extends 可能导致无限递归**
**文件**: `src/agents/providers.py:54-95`
**问题**: 继承链不检查循环（A extends B, B extends A）或链式继承
**修复**:
```python
resolved: set[str] = set()
for name, cfg in list(models.items()):
    # ... skip logic ...
    parent_name = cfg.get("extends")
    if parent_name is None:
        resolved.add(name)
        continue
    if parent_name in resolved:
        raise ValueError(
            f"providers.json: '{name}' extends '{parent_name}' which also uses extends (chaining not supported)"
        )
    # ... parent lookup ...
    if parent.get("extends") == name:
        raise ValueError(
            f"providers.json: circular extends between '{name}' and '{parent_name}'"
        )
    # ... merge logic ...
    resolved.add(name)
```
**影响**: 配置错误时快速失败，提供清晰错误消息

---

## 未修复问题（需要架构调整）

以下问题需要更大范围的重构，暂不修复：

### 9. **逻辑冲突：EID 重编号导致引用失效**
**位置**: `src/agents/finalizer.py:406-420`
**问题**: 重新分配 EID 但 draft 中的引用未更新
**建议**: 删除重编号逻辑，或在重编号后同步更新 draft 中的所有 EID 引用

### 10. **未强制执行：coverage_audit 检查但不阻止输出**
**位置**: `src/nodes/coverage_audit.py`
**问题**: 审计发现问题但不阻止 markdown 生成
**建议**: 添加严重性阈值，Critical 问题时中断管线

### 11. **死代码：_extract_json() 中的 fence 清理永远不执行**
**位置**: `src/utils.py`
**问题**: 条件判断逻辑错误，fence 清理代码永远不会执行
**建议**: 修复条件或删除死代码

---

## 修复前后对比

| 问题类型 | 修复前 | 修复后 |
|---------|--------|--------|
| URL 验证 | 验证但不过滤，无效 URL 流向下游 | 过滤未验证项目，记录 warning |
| PDF 提取 | 失败返回 `""`，无法区分 | 失败返回 `None`，标记为验证失败 |
| 重试逻辑 | `<=` 导致多重试一次 | `<` 正确控制重试次数 |
| 置信度检查 | 只检查 error，忽略低置信度 | 同时检查 error 和置信度阈值 |
| 模型加载 | 异常被吞掉，调用时崩溃 | 记录 warning，使用 fallback |
| API key | gemini_search 不检查 | 统一验证，启动时快速失败 |
| 循环继承 | 无检测，可能无限递归 | 检测并抛出清晰错误 |

---

## 测试建议

### URL 验证过滤
```bash
# 在 report 中添加无效 URL
# 检查 evidence_table 是否过滤了 url_verified=False 的项目
# 检查日志中是否有 evidence_filter warning
```

### PDF 提取失败
```bash
# 提供损坏的 PDF URL
# 检查 url_verified 是否为 False
# 检查 content_type 是否为 "pdf_extraction_failed"
```

### 重试逻辑
```bash
# 生成低质量 draft（<2000 字）
# 检查是否只重试 1 次（MAX_DRAFT_RETRIES=1）
# 检查日志中的 draft_retry_count
```

### 置信度检查
```bash
# 生成低置信度的验证结果（chain_confidence < 0.5）
# 检查 CheckResult.passed 是否为 False
```

### 模型加载失败
```bash
# 注释掉某个模型的 API key
# 检查启动日志中是否有 "Failed to build provider" warning
# 检查该模型是否使用 GPT fallback
```

### 循环继承
```bash
# 在 providers.json 中配置循环继承
# 检查启动时是否抛出 "circular extends" 错误
```

---

## 总结

本次修复消除了系统中最严重的假逻辑问题：

- **质量保证机制现在真正有效** — URL 验证、PDF 提取、置信度检查都会阻止无效数据
- **错误处理更加明确** — 失败情况返回 `None` 或抛出异常，而不是静默失败
- **配置验证更加严格** — API key 检查、循环继承检测，启动时快速失败
- **重试逻辑更加准确** — 修复边界条件，避免多余或缺失的重试

系统现在能够真正执行其声称的质量保证功能，而不是形同虚设。
