from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from schemas.models import ResearchFindings, AnalystInsight
from config.settings import get_settings
import json

settings = get_settings()

llm = ChatOpenAI(
    model=settings.kimi_model,
    api_key=settings.openrouter_api_key,
    base_url=settings.openrouter_base_url,
)


def analyst_agent(research: ResearchFindings) -> AnalystInsight:
    """
    Takes ResearchFindings and produces structured AnalystInsight
    with metrics, trends, risks, and opportunities.
    """

    findings_text = "\n\n".join(research.raw_findings[:10])  # cap to avoid token overflow

    system_prompt = """You are a senior financial analyst. Analyze the provided research findings and extract structured insights.

Respond ONLY with valid JSON in this exact format:
{
  "summary": "High level interpretation in 2-3 sentences",
  "key_metrics": {
    "metric_name": "value with unit/context"
  },
  "trends": ["trend 1", "trend 2"],
  "risks": ["risk 1", "risk 2"],
  "opportunities": ["opportunity 1", "opportunity 2"],
  "data_gaps": ["gap 1", "gap 2"]
}

Rules:
- key_metrics should extract actual numbers (revenue, EPS, growth %, P/E ratio, etc.) if present
- If no financial metrics found, return empty dict for key_metrics
- Be specific and data-driven, not vague
- Identify at least 2 risks and 2 opportunities where possible
- data_gaps should note what information would strengthen the analysis"""

    user_message = f"""Query: {research.query}
Query Type: {research.query_type}
Confidence in data: {research.confidence}

Research Findings:
{findings_text}

Sources used: {', '.join(research.sources[:5]) if research.sources else 'Uploaded document'}"""

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_message)
    ])

    try:
        raw = response.content.strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        data = json.loads(raw)
    except Exception:
        data = {
            "summary": response.content[:500],
            "key_metrics": {},
            "trends": ["Unable to parse structured trends"],
            "risks": ["Data parsing error — review raw findings"],
            "opportunities": ["Rerun with clearer query for better extraction"],
            "data_gaps": ["Structured extraction failed"]
        }

    return AnalystInsight(
        summary=data.get("summary", ""),
        key_metrics=data.get("key_metrics", {}),
        trends=data.get("trends", []),
        risks=data.get("risks", []),
        opportunities=data.get("opportunities", []),
        data_gaps=data.get("data_gaps", []),
    )