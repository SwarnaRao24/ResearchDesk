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
        return {**state, "research": research.model_dump()}
    except Exception as e:
        return {**state, "error": f"Researcher failed: {str(e)}"}


def run_analyst(state: GraphState) -> GraphState:
    try:
        research = ResearchFindings(**state["research"])
        analysis = analyst_agent(research)
        return {**state, "analysis": analysis.model_dump()}
    except Exception as e:
        return {**state, "error": f"Analyst failed: {str(e)}"}


def run_writer(state: GraphState) -> GraphState:
    try:
        research = ResearchFindings(**state["research"])
        analysis = AnalystInsight(**state["analysis"])

        # Pass revision instructions if this is a rewrite
        revision_instructions = None
        if state.get("review"):
            review = CriticReview(**state["review"])
            revision_instructions = review.revision_instructions

        draft = writer_agent(research, analysis, revision_instructions)
        return {**state, "draft": draft.model_dump()}
    except Exception as e:
        return {**state, "error": f"Writer failed: {str(e)}"}


def run_critic(state: GraphState) -> GraphState:
    try:
        research = ResearchFindings(**state["research"])
        analysis = AnalystInsight(**state["analysis"])
        draft = DraftReport(**state["draft"])

        review = critic_agent(research, analysis, draft)
        return {**state, "review": review.model_dump()}
    except Exception as e:
        return {**state, "error": f"Critic failed: {str(e)}"}


def finalize_report(state: GraphState) -> GraphState:
    draft = DraftReport(**state["draft"])
    review = CriticReview(**state["review"])

    # Append a metadata footer to the final report
    footer = f"""

---
*Research Desk | Confidence Score: {review.confidence_in_report:.0%} | Revisions: {state['revision_count']}*
"""
    final = draft.body + footer
    return {**state, "final_report": final}


# --- Routing logic ---

def should_revise(state: GraphState) -> str:
    """
    After Critic runs, decide: approve → finalize, revise → back to writer.
    Hard stop after max_revision_attempts to avoid infinite loops.
    """
    if state.get("error"):
        return "finalize"  # don't loop on errors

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