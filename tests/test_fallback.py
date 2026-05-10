import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agents.finalizer import _finalize_minimal_fallback
from src.models import ResearchPlan

state = {'topic': '测试主题', 'draft': ''}
result = _finalize_minimal_fallback(state)
plan = ResearchPlan(**result['final_plan'])

print(f'[OK] sections: {len(plan.sections)}')
print(f'[OK] challenges: {len(plan.challenges)}')
print(f'[OK] recommendations: {len(plan.recommendations)}')
print(f'[OK] sources: {len(plan.sources)}')
print(f'[OK] executive_summary: {len(plan.executive_summary)} chars')
print(f'[OK] section[0] content: {len(plan.sections[0].content)} chars')
print('All validations passed!')
