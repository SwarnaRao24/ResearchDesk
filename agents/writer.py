from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from schemas.models import ResearchFindings, AnalystInsight, DraftReport
from config.settings import get_settings

settings = get_settings()

llm = ChatOpenAI(
    model=settings.gemini_model,
    api_key=settings.openrouter_api_key,
    base_url=settings.openrouter_base_url,
)

def writer_agent(
    research: ResearchFindings,
    analysis: AnalystInsight,
    revision_instructions: str = None
) -> DraftReport:
    """
    Takes ResearchFindings + AnalystInsight and produces a polished DraftReport.
    Accepts optional revision_instructions from the Critic for rewrites.
    """

    metrics_text = "\n".join(
        [f"- {k}: {v}" for k, v in analysis.key_metrics.items()]
    ) if analysis.key_metrics else "No specific metrics extracted"

    system_prompt = """You are a professional financial writer. Write clear, accurate, well-structured reports for business and finance audiences.

Your report must follow this exact markdown structure:

# [Title]

## Executive Summary
2-3 sentences capturing the key finding.

## Key Findings
- Bullet points of the most important facts

## Financial Metrics
- Present any numbers/metrics clearly

## Trends & Outlook
Analysis of trends identified

## Risks
Key risk factors

## Opportunities
Key opportunities

## Sources
List the sources used

---
Rules:
- Be factual — only state what the research supports
- Use professional but accessible language
- Cite sources inline where relevant
- Do not fabricate metrics or data points
- If data is limited, say so clearly rather than speculate"""

    user_message = f"""Write a financial research report for this query: {research.query}

ANALYST SUMMARY:
{analysis.summary}

KEY METRICS:
{metrics_text}

TRENDS:
{chr(10).join(f'- {t}' for t in analysis.trends)}

RISKS:
{chr(10).join(f'- {r}' for r in analysis.risks)}

OPPORTUNITIES:
{chr(10).join(f'- {o}' for o in analysis.opportunities)}

DATA GAPS NOTED:
{chr(10).join(f'- {g}' for g in analysis.data_gaps)}

SOURCES:
{chr(10).join(research.sources[:8]) if research.sources else 'Uploaded document'}"""

    if revision_instructions:
        user_message += f"\n\nREVISION INSTRUCTIONS FROM CRITIC:\n{revision_instructions}\nPlease address all points above in this revised version."

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_message)
    ])

    report_body = response.content.strip()

    # Extract title from first line if markdown heading
    lines = report_body.split("\n")
    title = lines[0].replace("#", "").strip() if lines[0].startswith("#") else research.query

    # Extract executive summary (content after ## Executive Summary)
    exec_summary = analysis.summary
    if "## Executive Summary" in report_body:
        try:
            after = report_body.split("## Executive Summary")[1]
            exec_summary = after.split("##")[0].strip()
        except Exception:
            pass

    word_count = len(report_body.split())

    return DraftReport(
        title=title,
        executive_summary=exec_summary,
        body=report_body,
        citations=research.sources[:8],
        word_count=word_count,
    )