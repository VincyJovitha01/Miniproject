import os
import json
import shutil
import tempfile
from typing import List
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from core.orchestrator import stream_research_pipeline

app = FastAPI(
    title="ResearchGenAI API",
    description="Multi-Agent AI Research & Development Assistant Backend",
    version="2.0.0"
)

# Allow the Next.js/React frontend (local or deployed) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/api/health")
def health_check():
    return {"status": "online", "service": "ResearchGenAI Multi-Agent Engine"}

@app.post("/api/analyze")
async def analyze_papers(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="Please upload at least one PDF file.")

    temp_dir = tempfile.mkdtemp(prefix="research_genai_")
    saved_paths: List[str] = []

    try:
        for upload in files:
            if not upload.filename.lower().endswith(".pdf"):
                raise HTTPException(status_code=400, detail=f"Unsupported file type: {upload.filename}")
            dest_path = os.path.join(temp_dir, upload.filename)
            with open(dest_path, "wb") as buffer:
                shutil.copyfileobj(upload.file, buffer)
            saved_paths.append(dest_path)
    except Exception as e:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise e

    def event_generator():
        try:
            for update in stream_research_pipeline(saved_paths):
                # Stream each LangGraph node completion as Server-Sent Events (SSE)
                yield f"data: {json.dumps(update)}\n\n"
            yield "data: {\"step\": \"complete\"}\n\n"
        except Exception as err:
            yield f"data: {json.dumps({'step': 'error', 'detail': str(err)})}\n\n"
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)

    return StreamingResponse(event_generator(), media_type="text/event-stream")