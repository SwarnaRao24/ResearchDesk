from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional
import os
import uuid
import aiofiles

from graph.pipeline import run_pipeline
from tools.file_parser import parse_file
from config.settings import get_settings

settings = get_settings()

app = FastAPI(
    title="Research Desk",
    description="Multi-agent AI research system for financial and business intelligence.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Request/Response models ---

class ResearchRequest(BaseModel):
    query: str


class ResearchResponse(BaseModel):
    final_report: Optional[str]
    error: Optional[str]
    metadata: dict


# --- Health check ---

@app.get("/health")
async def health():
    return {"status": "ok", "service": "Research Desk"}


# --- Text-only research ---

@app.post("/research", response_model=ResearchResponse)
async def research(request: ResearchRequest):
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    try:
        result = run_pipeline(user_query=request.query)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# --- File upload + research ---

@app.post("/research/upload", response_model=ResearchResponse)
async def research_with_file(
    query: str = Form(default="Summarize and analyze this document."),
    file: UploadFile = File(...),
):
    # Validate file size
    contents = await file.read()
    size_mb = len(contents) / (1024 * 1024)
    if size_mb > settings.max_file_size_mb:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Max size is {settings.max_file_size_mb}MB."
        )

    # Parse file
    parsed = parse_file(file_bytes=contents, filename=file.filename)
    if not parsed["success"]:
        raise HTTPException(status_code=422, detail=parsed["error"])

    # Save to uploads dir for reference
    os.makedirs(settings.upload_dir, exist_ok=True)
    save_path = os.path.join(settings.upload_dir, f"{uuid.uuid4()}_{file.filename}")
    async with aiofiles.open(save_path, "wb") as f:
        await f.write(contents)

    # Run pipeline
    result = run_pipeline(
        user_query=query,
        file_content=parsed["content"],
        file_name=file.filename,
    )

    if result.get("error"):
        return JSONResponse(status_code=500, content=result)

    # Attach file metadata to response
    result["metadata"]["file_metadata"] = parsed.get("metadata", {})
    return result


# --- Pipeline introspection (useful for debugging + demos) ---

@app.post("/research/debug")
async def research_debug(request: ResearchRequest):
    """
    Same as /research but returns full intermediate agent outputs.
    Useful for demos and interviews to show the pipeline working.
    """
    from langgraph.graph import StateGraph
    from graph.pipeline import build_graph
    from schemas.models import ResearchFindings, AnalystInsight, DraftReport, CriticReview

    graph = build_graph()

    initial_state = {
        "user_query": request.query,
        "file_content": None,
        "file_name": None,
        "research": None,
        "analysis": None,
        "draft": None,
        "review": None,
        "revision_count": 0,
        "final_report": None,
        "error": None,
    }

    result = graph.invoke(initial_state)

    return {
        "final_report": result.get("final_report"),
        "error": result.get("error"),
        "debug": {
            "research": result.get("research"),
            "analysis": result.get("analysis"),
            "draft": result.get("draft"),
            "review": result.get("review"),
            "revision_count": result.get("revision_count", 0),
        }
    }