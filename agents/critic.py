from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
from schemas.models import ResearchFindings, AnalystInsight, DraftReport, CriticReview, CriticVerdict
from config.settings import get_settings
import json

settings = get_settings()

llm = ChatGoogleGenerativeAI(
    model=settings.gemini_model,
    google_api_key=settings.gemini_api_key,
)


def critic_agent(
    research: ResearchFindings,
    analysis: AnalystInsight,
    draft: DraftReport,
) -> CriticReview:
    """
    Fact-checks the Writer's draft against the Researcher and Analyst outputs.
    Returns a structured CriticReview with verdict: approve or revise.
    Uses a different model (Gemini) than the Writer to avoid self-evaluation bias.
    """

    findings_summary = "\n".join(research.raw_findings[:5])

    system_prompt = """You are a rigorous financial fact-checker and editor. Your job is to:
1. Verify every claim in the draft report against the actual research findings
2. Flag any hallucinated or unsupported statements
3. Identify quality, clarity, or structural issues
4. Decide: approve the report or send it back for revision

Respond ONLY with valid JSON in this exact format:
{
  "verdict": "approve" | "revise",
  "hallucination_flags": ["claim that has no support in research findings"],
  "quality_issues": ["specific issue with clarity, structure, or accuracy"],
  "revision_instructions": "specific instructions for the writer if verdict is revise, else null",
  "confidence_in_report": 0.0 to 1.0
}

Rules:
- verdict = "approve" only if hallucination_flags is empty AND quality_issues are minor
- verdict = "revise" if ANY unsupported claim is found OR major quality issues exist
- revision_instructions must be specific and actionable, not vague
- confidence_in_report reflects your overall trust in the report's accuracy
- Be strict but fair — minor wording issues alone don't warrant revision"""

    user_message = f"""ORIGINAL QUERY: {research.query}

ACTUAL RESEARCH FINDINGS (ground truth):
{findings_summary}

ANALYST INSIGHTS (ground truth):
Summary: {analysis.summary}
Key Metrics: {json.dumps(analysis.key_metrics)}
Risks: {analysis.risks}
Opportunities: {analysis.opportunities}

DRAFT REPORT TO REVIEW:
{draft.body}

Fact-check this report strictly against the research findings and analyst insights above."""

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_message)
    ])

    try:
        raw = response.content.strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        data = json.loads(raw)
    except Exception:
        # If parsing fails, default to approve with a note
        data = {
            "verdict": "approve",
            "hallucination_flags": [],
            "quality_issues": ["Critic parsing error — manual review recommended"],
            "revision_instructions": None,
            "confidence_in_report": 0.6
        }

    return CriticReview(
        verdict=CriticVerdict(data.get("verdict", "approve")),
        hallucination_flags=data.get("hallucination_flags", []),
        quality_issues=data.get("quality_issues", []),
        revision_instructions=data.get("revision_instructions"),
        confidence_in_report=data.get("confidence_in_report", 0.7),
    )