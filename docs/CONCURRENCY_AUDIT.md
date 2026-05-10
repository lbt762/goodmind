# 并发安全审查报告

## 审查范围

- 竞态条件（race condition）
- 共享状态的线程安全问题
- 死锁风险
- 资源泄漏（未关闭的连接、文件句柄）

---

## 发现的并发安全问题

### Critical 级别（1个）

#### 1. **竞态条件：全局单例的非线程安全初始化**

**位置**:
- `src/memory.py:166-177` - `_get_pipeline_memory()`, `_get_user_memory()`
- `src/memory.py:199-210` - `_get_reranker()`
- `src/rag_enhance.py:51-66` - `_get_llm()`
- `src/project.py:37-57` - `load_project_config()`
- `src/adapters/pg/db.py:15-24` - `get_pool()`

**问题**:
经典的 check-then-act 竞态条件：
```python
def _get_pipeline_memory() -> ChromaMemory:
    global _pipeline_memory
    if _pipeline_memory is None:  # ← Thread A 和 B 同时检查
        _pipeline_memory = ChromaMemory("pipeline")  # ← 两个线程都创建实例
    return _pipeline_memory
```

**并发场景**:
1. LangGraph 使用 asyncio，多个 coroutine 并发执行
2. 两个 node 同时调用 `memory_query()` → 同时调用 `_get_pipeline_memory()`
3. 两个线程都看到 `_pipeline_memory is None`
4. 两个线程都创建 `ChromaMemory` 实例
5. 后创建的实例覆盖先创建的实例 → **第一个实例泄漏**

**影响**:
- **资源泄漏**: ChromaDB 连接未关闭
- **数据不一致**: 两个实例可能操作不同的底层状态
- **性能下降**: 重复加载模型（reranker 1.1GB，embedding model 几百MB）

**风险评估**:
- **影响**: 内存泄漏 + 数据不一致
- **可利用性**: 高（正常并发场景必然触发）
- **严重性**: Critical

**修复方案**:
```python
import threading

_lock = threading.Lock()
_pipeline_memory: ChromaMemory | None = None

def _get_pipeline_memory() -> ChromaMemory:
    global _pipeline_memory
    if _pipeline_memory is None:
        with _lock:
            # Double-checked locking
            if _pipeline_memory is None:
                _pipeline_memory = ChromaMemory("pipeline")
    return _pipeline_memory
```

**注意**: asyncio 是单线程的，但如果使用 `asyncio.to_thread()` 或 `run_in_executor()`，仍会有多线程竞态。

---

### High 级别（2个）

#### 2. **资源泄漏：httpx.AsyncClient 未关闭**

**位置**: `src/search/adapters.py:36-43`, `src/search/adapters.py:71-78`

**问题**:
```python
c = client or httpx.AsyncClient(timeout=30)
try:
    resp = await c.get(...)
    return _extract_bing_results(resp.json())
finally:
    if client is None:
        await c.aclose()
```

如果 `resp.json()` 或 `_extract_bing_results()` 抛出异常，`finally` 块会执行，**但返回值已经构造完成**。

**真正的问题**: 如果 `_extract_bing_results()` 抛出异常，异常会传播，`finally` 正常执行。**这段代码实际上是安全的**。

**但存在隐患**: 如果未来有人在 `finally` 之前添加 `return`，会跳过 `finally`（Python 的 `finally` 在 `return` 之前执行，所以这个担心是多余的）。

**结论**: **无需修复**，当前代码正确。

---

#### 3. **死锁风险：嵌套 async with 可能死锁**

**位置**: `src/nodes/search.py:57-73`

**问题**:
```python
async with httpx.AsyncClient(...) as client:
    tasks = []
    for query in query_list:
        for adapter in adapters:
            tasks.append(_safe_adapter_search(adapter, query, 8, client))
    raw_outputs = await asyncio.gather(*tasks, return_exceptions=True)
```

如果 `adapter.search()` 内部也创建了 `async with httpx.AsyncClient()`，可能导致连接池耗尽。

**审查结果**:
- `BingSearchAdapter.search()` 接受 `client` 参数，不会创建新 client ✅
- `HttpSearchAdapter.search()` 接受 `client` 参数 ✅
- `GrokSearchAdapter.search()` 内部调用 `_non_streaming_search()`，后者创建新 client ❌

**实际代码**:
```python
# src/search/adapters.py:127-140
async def search(self, query: str, top_k: int, client: httpx.AsyncClient | None = None):
    # ... 构造 payload ...
    try:
        content = await _non_streaming_search(
            endpoint, payload, self.api_key, client  # ← 传递了 client
        )
```

检查 `_non_streaming_search()`:
```python
# src/search/adapters.py:380-405
async def _non_streaming_search(
    endpoint: str, payload: dict, api_key: str, client: httpx.AsyncClient | None = None,
):
    c = client or httpx.AsyncClient(timeout=timeout)
    try:
        resp = await c.post(...)
        return msg.get("content", "")
    finally:
        if client is None:
            await c.aclose()
```

**结论**: 代码正确传递了 `client`，**无死锁风险**。

---

### Medium 级别（1个）

#### 4. **共享状态修改：list/dict 的并发修改**

**位置**: `src/nodes/memory.py:92-104`

**问题**:
```python
async def _verify_url(item: dict[str, Any], client: httpx.AsyncClient) -> None:
    # ...
    item["url_verified"] = 200 <= resp.status_code < 400  # ← 修改共享 dict
    item["http_status"] = resp.status_code
```

多个 coroutine 并发修改同一个 `item` dict。

**风险评估**:
- **影响**: 在 CPython 中，dict 操作是原子的（GIL 保护），但在其他 Python 实现中可能不安全
- **可利用性**: 低（当前代码中每个 item 只被一个 coroutine 处理）
- **严重性**: Medium

**当前状态**:
```python
await asyncio.gather(*[_verify_url(item, vc) for item in new_items])
```
每个 `item` 只被一个 coroutine 处理，**无并发修改风险**。

**结论**: **无需修复**。

---

## 修复优先级

| 问题 | 严重性 | 可利用性 | 优先级 |
|------|--------|----------|--------|
| 全局单例竞态 | Critical | 高 | **P0** |
| httpx 资源泄漏 | High | - | 无需修复 |
| 死锁风险 | High | - | 无需修复 |
| 共享状态修改 | Medium | 低 | 无需修复 |

---

## 修复总结

**必须修复（P0）**:
1. 全局单例初始化加锁（5 处）

**无需修复**:
- httpx.AsyncClient 已正确关闭
- 无死锁风险（client 正确传递）
- 无共享状态并发修改（每个 item 独立处理）

---

## 额外发现：asyncio 最佳实践

**当前代码已遵循的最佳实践** ✅:
1. 使用 `async with` 管理资源生命周期
2. 使用 `asyncio.Semaphore` 限制并发数（`src/agents/url_verify.py:233`）
3. 使用 `asyncio.to_thread()` 包装 CPU 密集型操作（`src/nodes/memory.py:42`）
4. 使用 `return_exceptions=True` 防止单个任务失败导致整体失败

**无需改进**。
