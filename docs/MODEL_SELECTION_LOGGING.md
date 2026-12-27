# 模型选择日志系统

## 概述

记录每个阶段的模型选择决策，包括 meta_planner 的动态规划和各节点的模型使用情况。

## 日志内容

### 1. Meta-Planner 决策日志

记录 meta_planner 为每个 perspective 和 review_angle 分配的能力需求和选择的模型：

```json
{
  "stage": "meta_planner_decision",
  "status": "ok",
  "perspective_count": 5,
  "review_angle_count": 3,
  "perspectives": [
    {
      "name": "深度理论分析",
      "requirements": {"reasoning": 0.7, "long_context": 0.3},
      "provider": "gemini_thinking"
    }
  ],
  "review_angles": [
    {
      "name": "技术评审",
      "requirements": {"reasoning": 0.6, "creativity": 0.4},
      "provider": "claude"
    }
  ]
}
```

### 2. 模型选择详细日志

记录每次模型选择的评分过程：

```json
{
  "stage": "model_selection",
  "status": "ok",
  "context": "perspective: 深度理论分析",
  "requirements": {"reasoning": 0.7, "long_context": 0.3},
  "selected": "gemini_thinking",
  "scores": {
    "gemini_thinking": {
      "raw_score": 99.3,
      "reliability": 1.0,
      "final_score": 99.3,
      "breakdown": {
        "reasoning": {"score": 99, "weight": 0.7, "contribution": 69.3},
        "long_context": {"score": 100, "weight": 0.3, "contribution": 30.0}
      }
    },
    "claude": {
      "raw_score": 97.0,
      "reliability": 1.0,
      "final_score": 97.0
    }
  }
}
```

### 3. 节点执行日志

记录每个节点使用的模型：

```json
{
  "stage": "deep_analysis_model",
  "status": "selected",
  "provider": "gemini_thinking"
}
```

## 查看日志

### 命令行工具

```bash
python scripts/view_model_logs.py projects/yf/runs/run-20260327T045115Z-2738f53e
```

**输出示例：**

```
================================================================================
Model Selection Log: run-20260327T045115Z-2738f53e
================================================================================

📋 META-PLANNER DECISIONS
   Perspectives: 5
   Review Angles: 3

   🔍 深度理论分析
      Requirements: {'reasoning': 0.7, 'long_context': 0.3}
      → Model: gemini_thinking

   🔍 最新进展追踪
      Requirements: {'realtime': 0.6, 'reasoning': 0.3, 'speed': 0.1}
      → Model: grok

🎯 perspective: 深度理论分析
   Requirements: {'reasoning': 0.7, 'long_context': 0.3}
   Selected: gemini_thinking

   ✓ gemini_thinking: 99.3
      (raw: 99.3, reliability: 1.00)
        reasoning: 99 × 0.7 = 69.3
        long_context: 100 × 0.3 = 30.0

     claude: 97.0
      (raw: 97.0, reliability: 1.00)

     gpt: 93.3
      (raw: 93.3, reliability: 1.00)

⚙️  deep_analysis: gemini_thinking
⚙️  draft: gemini
⚙️  verify: gpt_fast
```

### 编程访问

```python
import json
from pathlib import Path

run_dir = Path("projects/yf/runs/run-20260327T045115Z-2738f53e")
events_path = run_dir / "events.jsonl"

with events_path.open("r") as f:
    for line in f:
        event = json.loads(line)
        if event["stage"] == "model_selection":
            print(f"{event['context']}: {event['selected']}")
```

## 日志位置

所有日志记录在 `{run_dir}/events.jsonl` 中，每行一个 JSON 事件。

## 实现细节

### 全局 Logger 设置

```python
# main.py
from src.context import set_current_run_logger
set_current_run_logger(logger)
```

### 模型选择日志

```python
# src/agents/providers.py
def match(self, requirements, context=""):
    # ... 评分逻辑 ...
    self._log_selection(requirements, best_name, all_scores, context)
```

### 节点执行日志

```python
# src/agents/analyst.py
from src.node_logger import log_stage_model
provider = registry.get_stage_provider_name("deep_analysis")
log_stage_model("deep_analysis", provider)
```

## 日志字段说明

| 字段 | 说明 |
|------|------|
| `ts` | 时间戳 (ISO 8601) |
| `run_id` | 运行 ID |
| `stage` | 阶段名称 |
| `status` | 状态 (ok/error/start) |
| `context` | 上下文信息 (如 perspective 名称) |
| `requirements` | 能力需求 (权重字典) |
| `selected` | 选中的模型 |
| `scores` | 所有候选模型的评分详情 |
| `provider` | 使用的模型名称 |

## 用途

1. **调试模型选择** — 查看为什么某个阶段选择了特定模型
2. **优化权重配置** — 分析评分分布，调整 `stage_requirements`
3. **性能分析** — 统计各模型的使用频率和可靠性
4. **审计追踪** — 记录完整的模型使用历史
