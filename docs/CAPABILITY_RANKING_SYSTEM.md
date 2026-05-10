# 能力排行榜系统

## 概述

多维度能力评分系统，替代原有的单一标签匹配机制。每个模型在 8 个能力维度上有独立评分（0-100），pipeline 各阶段通过加权评分选择最佳模型。

## 能力维度

| 维度 | 说明 | 高分模型 |
|------|------|----------|
| `reasoning` | 深度推理、逻辑分析、交叉引用 | claude_thinking(98), claude(95), gpt(90) |
| `structured_output` | 可靠的 JSON/schema 输出 | gpt(95), gemini(92), gpt_fast(90) |
| `speed` | 低延迟、适合并行任务 | gpt_nano(100), gpt_fast(95), gemini_fast(92) |
| `long_context` | 长上下文处理能力 | gemini(100), claude(95), claude_thinking(95) |
| `creativity` | 创造性综合、新颖视角 | claude(95), claude_thinking(92), gpt(88) |
| `cost_efficiency` | 成本效益比 | gpt_nano(100), gpt_fast(90), gemini_fast(88) |
| `realtime` | 实时信息、最新动态 | grok(100), gemini_search(95), gemini(70) |
| `grounding` | 事实验证、引用准确性 | gemini_search(100), grok(85), gemini(75) |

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

**示例计算（deep_analysis）：**

```
requirements = {"reasoning": 0.6, "long_context": 0.3, "creativity": 0.1}

claude_thinking:
  reasoning: 98 * 0.6 = 58.8
  long_context: 95 * 0.3 = 28.5
  creativity: 92 * 0.1 = 9.2
  total = 96.5 * reliability

claude:
  reasoning: 95 * 0.6 = 57.0
  long_context: 95 * 0.3 = 28.5
  creativity: 95 * 0.1 = 9.5
  total = 95.0 * reliability

gpt:
  reasoning: 90 * 0.6 = 54.0
  long_context: 80 * 0.3 = 24.0
  creativity: 88 * 0.1 = 8.8
  total = 86.8 * reliability

→ claude_thinking 胜出
```

## 配置文件

### `providers.json`

```json
{
  "capability_rankings": {
    "reasoning": [
      {"model": "claude_thinking", "score": 98},
      {"model": "claude", "score": 95}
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
