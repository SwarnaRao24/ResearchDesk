from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from schemas.models import ResearchFindings, QueryType
from tools.tavily_search import search_web
from config.settings import get_settings
import json

settings = get_settings()

llm = ChatOpenAI(
    model=settings.kimi_model,
    api_key=settings.openrouter_api_key,
    base_url=settings.openrouter_base_url,
)


def researcher_agent(user_query: str, file_content: str = None) -> ResearchFindings:
    """
    Determines query type, generates search queries, runs Tavily search,
    and returns structured ResearchFindings.
    """

    # Step 1: Determine query type and generate search queries
    system_prompt = """You are a financial research agent. Your job is to:
1. Determine if the user query needs web research, file analysis, or both
2. Generate 2-4 precise search queries to find the most relevant financial/business information

Respond ONLY with valid JSON in this exact format:
{
  "query_type": "web_research" | "file_analysis" | "hybrid",
  "search_queries": ["query1", "query2", ...],
  "reasoning": "brief explanation"
}

Rules:
- If user uploaded a file and asks about it: query_type = "file_analysis", no search queries needed
- If user asks about current market/news/stocks: query_type = "web_research"
- If user asks about a file AND wants market context: query_type = "hybrid"
- Keep search queries specific, financial, and targeted"""

    user_message = f"User query: {user_query}"
    if file_content:
        user_message += f"\n\nUser has uploaded a file. File preview (first 500 chars):\n{file_content[:500]}"

    response = llm.invoke([
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_message)
    ])

    # Parse query plan
    try:
        raw = response.content.strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        query_plan = json.loads(raw)
    except Exception:
        query_plan = {
            "query_type": "hybrid" if file_content else "web_research",
            "search_queries": [user_query],
            "reasoning": "Fallback to default query plan"
        }

    query_type = QueryType(query_plan.get("query_type", "web_research"))
    search_queries = query_plan.get("search_queries", [user_query])

    # Step 2: Execute search if needed
    web_findings = []
    sources = []

    if query_type in {QueryType.WEB_RESEARCH, QueryType.HYBRID}:
        search_results = search_web(search_queries)
        web_findings = search_results["findings"]
        sources = search_results["sources"]

    # Step 3: Include file content if needed
    file_findings = []
    if file_content and query_type in {QueryType.FILE_ANALYSIS, QueryType.HYBRID}:
        file_findings = [f"[From uploaded document]:\n{file_content[:3000]}"]

    all_findings = web_findings + file_findings

    # Step 4: Assess confidence
    confidence = 0.9 if all_findings else 0.2
    if query_type == QueryType.HYBRID and web_findings and file_findings:
        confidence = 0.95

    return ResearchFindings(
        query=user_query,
        query_type=query_type,
        sources=sources,
        raw_findings=all_findings,
        confidence=confidence,
        search_queries_used=search_queries if query_type != QueryType.FILE_ANALYSIS else [],
    )