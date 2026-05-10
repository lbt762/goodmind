# 安全审查报告

## 审查范围

- 输入验证和注入攻击防护
- 敏感信息泄露
- 不安全的反序列化
- SSRF（服务端请求伪造）风险

---

## 发现的安全问题

### Critical 级别（0个）

无 Critical 级别安全问题。

---

### High 级别（2个）

#### 1. **SSRF 风险：用户可控的 URL 请求**

**位置**:
- `src/tools/verify.py:31` - `verify_url()` 工具
- `src/agents/url_verify.py` - `_check_url()` 函数
- `src/nodes/memory.py:97` - report-discovered evidence 验证

**问题**:
用户可以通过以下途径注入任意 URL：
1. 搜索结果中的 URL（来自外部搜索引擎）
2. LLM 生成的 EVIDENCE_ITEM 中的 URL
3. `verify_url` 工具的直接调用

这些 URL 会被直接请求，可能导致：
- 访问内网服务（`http://127.0.0.1:6379`、`http://192.168.1.1/admin`）
- 端口扫描（通过超时判断端口开放状态）
- 读取本地文件（`file:///etc/passwd`）

**当前防护**:
- `_classify_source()` 只做域名分类，不阻止内网 IP
- 没有 URL scheme 白名单（允许 `file://`、`ftp://` 等）
- 没有内网 IP 黑名单

**风险评估**:
- **影响**: 攻击者可以探测内网拓扑、访问未授权服务
- **可利用性**: 高（只需在搜索结果或 LLM 输出中注入恶意 URL）
- **严重性**: High

**修复方案**:
```python
import ipaddress
from urllib.parse import urlparse

def _is_safe_url(url: str) -> bool:
    """Validate URL to prevent SSRF attacks."""
    try:
        parsed = urlparse(url)

        # 1. Scheme whitelist
        if parsed.scheme not in ("http", "https"):
            return False

        # 2. Block private/loopback IPs
        hostname = parsed.hostname
        if not hostname:
            return False

        # Try to resolve as IP
        try:
            ip = ipaddress.ip_address(hostname)
            if ip.is_private or ip.is_loopback or ip.is_link_local:
                return False
        except ValueError:
            # Not an IP, check for localhost aliases
            if hostname.lower() in ("localhost", "0.0.0.0", "[::]"):
                return False

        # 3. Block cloud metadata endpoints
        if hostname in ("169.254.169.254", "metadata.google.internal"):
            return False

        return True
    except Exception:
        return False

# Apply in all URL request sites
if not _is_safe_url(url):
    result["url_verified"] = False
    result["error"] = "URL blocked by SSRF protection"
    return result
```

**注意**: DNS rebinding 攻击仍可能绕过 IP 检查（域名先解析到公网 IP 通过检查，后解析到内网 IP）。完整防护需要在请求时再次验证解析后的 IP。

---

#### 2. **敏感信息泄露：API key 记录到日志**

**位置**:
- `src/agents/providers.py` - 所有 `_build_*` 函数
- `src/config.py:11` - 硬编码的默认 API key

**问题**:
1. **日志泄露风险**: 如果 LLM 调用失败，异常堆栈可能包含 API key
   ```python
   # 当前代码
   llm = ChatOpenAI(api_key=api_key, ...)  # api_key 在对象 repr 中
   resp = await llm.ainvoke(...)  # 异常时 llm 对象被打印
   ```

2. **硬编码默认值**: `DEFAULT_OPENAI_API_KEY = "your-api-key-1"`
   - 虽然是占位符，但如果用户误用会导致请求失败时泄露
   - 更好的做法是默认为空字符串，强制用户配置

**风险评估**:
- **影响**: API key 泄露到日志文件，可能被未授权访问
- **可利用性**: 中（需要访问日志文件或错误输出）
- **严重性**: High

**修复方案**:
```python
# 1. 移除硬编码默认值
DEFAULT_OPENAI_API_KEY = ""  # 强制从环境变量读取

# 2. 在异常处理中过滤敏感信息
def _sanitize_error(error: Exception) -> str:
    """Remove API keys from error messages."""
    msg = str(error)
    # Redact common API key patterns
    msg = re.sub(r'(api[_-]?key["\s:=]+)[a-zA-Z0-9_-]{20,}', r'\1***REDACTED***', msg, flags=re.IGNORECASE)
    msg = re.sub(r'(bearer\s+)[a-zA-Z0-9_-]{20,}', r'\1***REDACTED***', msg, flags=re.IGNORECASE)
    return msg

# 3. 在日志记录时使用
except Exception as e:
    logger.error("LLM call failed: %s", _sanitize_error(e))
```

---

### Medium 级别（3个）

#### 3. **路径遍历风险：文件名未充分清理**

**位置**: `src/logger.py:54`

**问题**:
```python
safe_name = "".join(c if c not in '<>:"/\\|?*' else '_' for c in filename)
path = self.run_dir / safe_name
```

虽然过滤了 Windows 非法字符，但没有防止路径遍历：
- `../../../etc/passwd` → `.._.._.._.._etc_passwd`（仍包含 `..`）
- 攻击者可以通过 LLM 输出控制 `filename`（例如在 `save_text()` 调用中）

**风险评估**:
- **影响**: 写入任意目录（受进程权限限制）
- **可利用性**: 低（需要 LLM 输出包含恶意文件名）
- **严重性**: Medium

**修复方案**:
```python
from pathlib import Path

def _sanitize_filename(filename: str) -> str:
    """Sanitize filename to prevent path traversal."""
    # Remove path separators and parent directory references
    safe = filename.replace("/", "_").replace("\\", "_").replace("..", "_")
    # Remove Windows illegal chars
    safe = "".join(c if c not in '<>:"|?*' else '_' for c in safe)
    # Limit length
    return safe[:200]

path = self.run_dir / _sanitize_filename(filename)
```

---

#### 4. **JSON 注入：用户输入未转义直接拼接到 JSON**

**位置**: 多处 JSON 序列化

**问题**:
虽然代码使用 `json.dumps()` 而非字符串拼接，但在某些地方直接将用户输入嵌入 JSON：
- `src/adapters/pg/memory.py:72` - `json.dumps(meta)` 其中 `meta` 来自用户输入
- `src/adapters/pg/run_store.py:35` - `json.dumps(result)` 其中 `result` 可能包含 LLM 输出

**当前状态**:
使用 `json.dumps()` 已经正确转义，**不存在注入风险**。

**建议**:
保持使用 `json.dumps()` 而非 f-string 拼接 JSON。

---

#### 5. **SQL 注入：参数化查询使用正确**

**位置**: `src/adapters/pg/*.py`

**审查结果**:
所有 SQL 查询都使用参数化（`$1`, `$2` 占位符），**不存在 SQL 注入风险**。

示例：
```python
# ✅ 安全：参数化查询
await conn.execute(
    "SELECT * FROM runs WHERE id=$1 AND user_id=$2",
    run_id, self._user_id,
)

# ❌ 不安全（代码中未发现）：字符串拼接
# await conn.execute(f"SELECT * FROM runs WHERE id='{run_id}'")
```

---

#### 6. **不安全的反序列化：YAML/JSON 加载**

**位置**:
- `src/project.py:44` - `yaml.safe_load()`
- 多处 `json.loads()`

**审查结果**:
- YAML 使用 `safe_load()` 而非 `load()`，**安全**
- JSON 使用 `json.loads()` 而非 `pickle.loads()`，**安全**

**无需修复**。

---

## 修复优先级

| 问题 | 严重性 | 可利用性 | 优先级 |
|------|--------|----------|--------|
| SSRF 风险 | High | 高 | **P0** |
| API key 泄露 | High | 中 | **P1** |
| 路径遍历 | Medium | 低 | P2 |

---

## 修复总结

**必须修复（P0-P1）**:
1. 添加 SSRF 防护：URL scheme 白名单 + 内网 IP 黑名单
2. 过滤日志中的敏感信息：正则替换 API key 模式

**建议修复（P2）**:
3. 增强文件名清理：移除 `..` 和路径分隔符

**无需修复**:
- SQL 注入：已正确使用参数化查询
- JSON 注入：已正确使用 `json.dumps()`
- 不安全反序列化：已使用 `yaml.safe_load()` 和 `json.loads()`
