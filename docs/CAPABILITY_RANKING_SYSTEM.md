# 能力排行榜系统

## 概述

多维度能力评分系统，替代原有的单一标签匹配机制。每个模型在 8 个能力维度上有独立评分（0-100），pipeline 各阶段通过加权评分选择最佳模型。

## 能力维度

| 维度 | 说明 | 高分模型 |
|------|------|----------|
| `reasoning` | 深度推理、逻辑分析、交叉引用 | gpt(99), gemini_thinking(99), gemini(98), claude(97) |
| `structured_output` | 可靠的 JSON/schema 输出 | gpt(99), claude(99), gemini(98) |
| `speed` | 低延迟、适合并行任务 | gemini_fast(98), gpt(82), gpt_fast(78) |
| `long_context` | 长上下文处理能力 | gemini(100), claude(97), claude_hk/cc(95) |
| `creativity` | 创造性综合、新颖视角 | claude(99), claude_hk/cc(97), gpt(88) |
| `cost_efficiency` | 成本效益比 | gpt_fast(90), gemini_fast(88), gpt(60) |
| `realtime` | 实时信息、最新动态 | gemini_search(100), grok(100), gemini(72) |
| `grounding` | 事实验证、引用准确性 | gemini_search(100), grok(85), gemini_thinking(82) |

## 实测校准

可用以下命令对当前 `.env` 中已启用的模型执行统一冒烟基准：

```powershell
.\.venv\Scripts\python.exe scripts\benchmark_models.py `
  --models gpt gpt_fast claude gemini gemini_fast gemini_thinking gemini_search `
  --output data\model_benchmark.json
```

基准自动检查确定性推理、严格 JSON、长上下文取值、响应延迟和搜索来源。能力分表示模型
层级与支持的能力，不能直接等同于一次小样本正确率；实测正确率作为运行观测单独保存，并由
历史可靠性机制处理持续性故障。延迟和协议遵循能力可用于校准 `speed` 与
`structured_output`。创造力、价格效率、实时性和最大上下文容量在没有对应可靠测量时保留
配置分数。模型不可用时应从候选集合停用，而不是让其他实际模型继承其旧分数。

2026-08-28 对 `claude-opus-5` 的实测结果为：推理 91、结构化输出 100、长上下文
取值 100，5 次调用中位延迟 2.661 秒。能力排行保留模型层级判断，因此没有直接把单次
推理正确率当作最终能力分。网关未提供 `claude-opus-5-thinking`，对应别名已显式停用；
需要深度分析或技术评审的旧角色直接使用可用的 `claude` 基础模型。

## 阶段配置

### 固定阶段（`providers.json` → `stage_requirements`）

```json
{
  "meta_planner": {
    "reasoning": 0.7,
    "structured_output": 0.2,
    "creativity": 0.1
  },
  "deep_analysis": {
    "reasoning": 0.6,
    "long_context": 0.3,
    "creativity": 0.1
  },
  "draft": {
    "reasoning": 0.4,
    "structured_output": 0.4,
    "speed": 0.2
  },
  "verify": {
    "structured_output": 0.6,
    "speed": 0.3,
    "cost_efficiency": 0.1
  }
}
```

### 动态阶段（meta_planner 输出）

meta_planner 根据研究主题动态生成每个 perspective 和 review_angle 的能力需求：

```json
{
  "perspectives": [
    {
      "name": "深度理论分析",
      "requirements": {
        "reasoning": 0.7,
        "long_context": 0.3
      }
    },
    {
      "name": "最新进展追踪",
      "requirements": {
        "realtime": 0.6,
        "reasoning": 0.3,
        "speed": 0.1
      }
    }
  ]
}
```

## 选择算法

```python
def select_model(requirements: dict[str, float]) -> str:
    scores = {}
    for model in available_models:
        total_score = 0
        for capability, weight in requirements.items():
            model_score = capability_rankings[capability][model]
            total_score += model_score * weight

        # 应用历史可靠性惩罚
        reliability = policy.get_provider_reliability(model)
        scores[model] = total_score * reliability

    return max(scores, key=scores.get)
```

**示例计算（write_report）：**

```
requirements = {
  "reasoning": 0.35,
  "long_context": 0.3,
  "structured_output": 0.25,
  "speed": 0.1
}

claude:
  reasoning: 97 * 0.35 = 33.95
  long_context: 97 * 0.3 = 29.1
  structured_output: 99 * 0.25 = 24.75
  speed: 84 * 0.1 = 8.4
  total = 96.2 * reliability

gemini:
  reasoning: 98 * 0.35 = 34.3
  long_context: 100 * 0.3 = 30.0
  structured_output: 98 * 0.25 = 24.5
  speed: 72 * 0.1 = 7.2
  total = 96.0 * reliability

gpt:
  reasoning: 99 * 0.35 = 34.65
  long_context: 80 * 0.3 = 24.0
  structured_output: 99 * 0.25 = 24.75
  speed: 82 * 0.1 = 8.2
  total = 91.6 * reliability

→ 无可靠性调整时 claude 胜出
```

## 配置文件

### `providers.json`

```json
{
  "capability_rankings": {
    "reasoning": [
      {"model": "gpt", "score": 99},
      {"model": "gemini", "score": 98},
      {"model": "claude", "score": 97}
    ]
  },
  "stage_requirements": {
    "deep_analysis": {"reasoning": 0.6, "long_context": 0.3}
  }
}
```

### `prompts.yaml` → `meta_planner`

提示词已更新，要求 LLM 输出 `requirements` 字段（能力权重字典）而不是 `needs` 字段（标签列表）。

## 兼容性

- ✅ 向后兼容：如果 perspective 仍使用旧的 `needs: ["reasoning"]` 格式，会自动转换为 `requirements: {"reasoning": 1.0}`
- ✅ Fallback：如果阶段未配置 requirements，默认使用 `{"reasoning": 0.5, "structured_output": 0.5}`
- ✅ 可靠性：保留原有的 policy 可靠性惩罚机制

## 优势

1. **多维度评估** — 不再是简单的标签匹配，而是加权评分
2. **动态调整** — meta_planner 可以根据主题特点调整权重
3. **透明可调** — 能力分数和权重都在配置文件中，易于调优
4. **精细控制** — 每个阶段可以独立配置能力需求
