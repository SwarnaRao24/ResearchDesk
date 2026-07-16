from pydantic import BaseModel, Field
from typing import Optional
from enum import Enum


# --- Enums ---

class CriticVerdict(str, Enum):
    APPROVE = "approve"
    REVISE = "revise"


class QueryType(str, Enum):
    WEB_RESEARCH = "web_research"
    FILE_ANALYSIS = "file_analysis"
    HYBRID = "hybrid"


# --- Agent I/O Contracts ---

class ResearchFindings(BaseModel):
    query: str = Field(description="Original user query")
    query_type: QueryType = Field(description="Whether this needs web, file, or both")
    sources: list[str] = Field(description="URLs or file names used")
    raw_findings: list[str] = Field(description="Key facts and data points found")
    confidence: float = Field(ge=0.0, le=1.0, description="Confidence score 0-1")
    search_queries_used: list[str] = Field(description="Actual queries sent to Tavily")


class AnalystInsight(BaseModel):
    summary: str = Field(description="High level interpretation of findings")
    key_metrics: dict[str, str] = Field(description="Extracted financial metrics if any")
    trends: list[str] = Field(description="Identified trends or patterns")
    risks: list[str] = Field(description="Risk factors identified")
    opportunities: list[str] = Field(description="Opportunities identified")
    data_gaps: list[str] = Field(description="What data was missing or unclear")


class DraftReport(BaseModel):
    title: str = Field(description="Report title")
    executive_summary: str = Field(description="2-3 sentence summary")
    body: str = Field(description="Full report body in markdown")
    citations: list[str] = Field(description="Sources cited in the report")
    word_count: int = Field(description="Approximate word count")


class CriticReview(BaseModel):
    verdict: CriticVerdict = Field(description="approve or revise")
    hallucination_flags: list[str] = Field(description="Claims not supported by research findings")
    quality_issues: list[str] = Field(description="Clarity, structure, or accuracy issues")
    revision_instructions: Optional[str] = Field(
        default=None,
        description="Specific instructions for the Writer if verdict is revise"
    )
    confidence_in_report: float = Field(ge=0.0, le=1.0, description="Critic's confidence in final output")


# --- Pipeline State ---

class AgentState(BaseModel):
    # Input
    user_query: str
    file_content: Optional[str] = None
    file_name: Optional[str] = None

    # Agent outputs (filled progressively)
    research: Optional[ResearchFindings] = None
    analysis: Optional[AnalystInsight] = None
    draft: Optional[DraftReport] = None
    review: Optional[CriticReview] = None

    # Control flow
    revision_count: int = 0
    final_report: Optional[str] = None
    error: Optional[str] = None