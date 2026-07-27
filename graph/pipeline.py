from typing import TypedDict, Optional
from langgraph.graph import StateGraph, END
from schemas.models import (
    AgentState,
    ResearchFindings,
    AnalystInsight,
    DraftReport,
    CriticReview,
    CriticVerdict,
)
from agents.researcher import researcher_agent
from agents.analyst import analyst_agent
from agents.writer import writer_agent
from agents.critic import critic_agent
from config.settings import get_settings

settings = get_settings()


# --- LangGraph requires a TypedDict for state ---

class GraphState(TypedDict):
    user_query: str
    file_content: Optional[str]
    file_name: Optional[str]
    research: Optional[dict]
    analysis: Optional[dict]
    draft: Optional[dict]
    review: Optional[dict]
    revision_count: int
    final_report: Optional[str]
    error: Optional[str]


# --- Node functions ---

def run_researcher(state: GraphState) -> GraphState:
    try:
        research = researcher_agent(
            user_query=state["user_query"],
            file_content=state.get("file_content"),
        )
        state["research"] = research.model_dump()
        return state
    except Exception as e:
        state["error"] = f"Researcher failed: {str(e)}"
        return state


def run_analyst(state: GraphState) -> GraphState:
    try:
        if not state.get("research"):
            state["error"] = "Analyst failed: no research findings available"
            return state
        research = ResearchFindings(**state["research"])
        analysis = analyst_agent(research)
        state["analysis"] = analysis.model_dump()
        return state
    except Exception as e:
        state["error"] = f"Analyst failed: {str(e)}"
        return state


def run_writer(state: GraphState) -> GraphState:
    try:
        if not state.get("research") or not state.get("analysis"):
            state["error"] = "Writer failed: missing research or analysis"
            return state
        research = ResearchFindings(**state["research"])
        analysis = AnalystInsight(**state["analysis"])

        revision_instructions = None
        if state.get("review"):
            review = CriticReview(**state["review"])
            revision_instructions = review.revision_instructions

        draft = writer_agent(research, analysis, revision_instructions)
        state["draft"] = draft.model_dump()
        return state
    except Exception as e:
        state["error"] = f"Writer failed: {str(e)}"
        return state


def run_critic(state: GraphState) -> GraphState:
    try:
        if not state.get("research") or not state.get("analysis") or not state.get("draft"):
            state["error"] = "Critic failed: missing upstream outputs"
            return state
        research = ResearchFindings(**state["research"])
        analysis = AnalystInsight(**state["analysis"])
        draft = DraftReport(**state["draft"])

        review = critic_agent(research, analysis, draft)
        state["review"] = review.model_dump()
        return state
    except Exception as e:
        state["error"] = f"Critic failed: {str(e)}"
        return state


def increment_revision(state: GraphState) -> GraphState:
    state["revision_count"] = state.get("revision_count", 0) + 1
    return state


def finalize_report(state: GraphState) -> GraphState:
    if not state.get("draft"):
        error_msg = state.get("error") or "Pipeline failed before report was generated."
        state["final_report"] = f"Error: {error_msg}"
        return state

    draft = DraftReport(**state["draft"])
    confidence = 0.0
    revision_count = state.get("revision_count", 0)

    if state.get("review"):
        review = CriticReview(**state["review"])
        confidence = review.confidence_in_report

    footer = f"""

---
*Research Desk | Confidence Score: {confidence:.0%} | Revisions: {revision_count}*
"""
    state["final_report"] = draft.body + footer
    return state


def should_revise(state: GraphState) -> str:
    # Always finalize if there's an error or missing review/draft
    if state.get("error"):
        return "finalize"
    if not state.get("review"):
        return "finalize"
    if not state.get("draft"):
        return "finalize"

    review = CriticReview(**state["review"])
    revision_count = state.get("revision_count", 0)

    if review.verdict == CriticVerdict.REVISE and revision_count < settings.max_revision_attempts:
        return "revise"
    return "finalize"

def increment_revision(state: GraphState) -> GraphState:
    return {**state, "revision_count": state.get("revision_count", 0) + 1}


# --- Build the graph ---

def build_graph() -> StateGraph:
    graph = StateGraph(GraphState)

    # Add nodes
    graph.add_node("researcher", run_researcher)
    graph.add_node("analyst", run_analyst)
    graph.add_node("writer", run_writer)
    graph.add_node("critic", run_critic)
    graph.add_node("increment_revision", increment_revision)
    graph.add_node("finalize", finalize_report)

    # Sequential edges
    graph.set_entry_point("researcher")
    graph.add_edge("researcher", "analyst")
    graph.add_edge("analyst", "writer")
    graph.add_edge("writer", "critic")

    # Conditional edge: approve → finalize, revise → increment → writer
    graph.add_conditional_edges(
        "critic",
        should_revise,
        {
            "finalize": "finalize",
            "revise": "increment_revision",
        }
    )
    graph.add_edge("increment_revision", "writer")
    graph.add_edge("finalize", END)

    return graph.compile()


# --- Public runner function ---

def run_pipeline(user_query: str, file_content: str = None, file_name: str = None) -> dict:
    """
    Main entry point. Takes user query + optional file content,
    runs the full multi-agent pipeline, returns structured result.
    """
    graph = build_graph()

    initial_state: GraphState = {
        "user_query": user_query,
        "file_content": file_content,
        "file_name": file_name,
        "research": None,
        "analysis": None,
        "draft": None,
        "review": None,
        "revision_count": 0,
        "final_report": None,
        "error": None,
    }

    result = graph.invoke(initial_state)

    # Return clean response
    return {
        "final_report": result.get("final_report"),
        "error": result.get("error"),
        "metadata": {
            "query": user_query,
            "file_used": file_name,
            "revision_count": result.get("revision_count", 0),
            "query_type": result["research"]["query_type"] if result.get("research") else None,
            "sources": result["research"]["sources"] if result.get("research") else [],
            "confidence": result["review"]["confidence_in_report"] if result.get("review") else None,
            "critic_verdict": result["review"]["verdict"] if result.get("review") else None,
        }
    }