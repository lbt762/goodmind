from __future__ import annotations

from pydantic import BaseModel, Field


class KeyFinding(BaseModel):
    """A specific research finding backed by evidence."""
    finding: str = Field(min_length=10)
    evidence_ids: str = Field(min_length=3)
    significance: str = Field(min_length=5)


class ReportSection(BaseModel):
    """A flexible report section — title and content driven by research topic."""
    title: str = Field(min_length=5)
    content: str = Field(min_length=800)
    key_findings: list[KeyFinding] = Field(default_factory=list)


class Challenge(BaseModel):
    """An open problem or risk identified in the research."""
    problem: str = Field(min_length=10)
    impact: str = Field(min_length=20)
    status: str = Field(min_length=3)


class Recommendation(BaseModel):
    title: str = Field(min_length=5)
    rationale: str = Field(min_length=50)
    priority: str = Field(min_length=2)


class Source(BaseModel):
    title: str = Field(min_length=3)
    url: str = Field(min_length=8)
    snippet: str = Field(min_length=10)


class ResearchPlan(BaseModel):
    """Generic research report — sections are topic-driven, not hardcoded."""
    topic: str = Field(min_length=5)
    generated_at: str = Field(min_length=10)
    research_question: str = Field(min_length=20)
    executive_summary: str = Field(min_length=200)

    sections: list[ReportSection] = Field(min_length=4)
    challenges: list[Challenge] = Field(min_length=2)
    recommendations: list[Recommendation] = Field(min_length=3)

    sources: list[Source] = Field(min_length=3)
