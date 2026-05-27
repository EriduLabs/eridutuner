import os
import json
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from typing import List, Dict, Any
from eridutuner.data_store.database import Database
from eridutuner.pipeline.formatter import EriduDataParser
from eridutuner.engine.trainer import EriduTrainer

router = APIRouter(prefix="/api")

@router.post("/datasets")
async def upload_dataset(file: UploadFile = File(...)):
    """Uploads and normalizes a dataset for training."""
    try:
        # Save file temporarily
        os.makedirs("data/uploads", exist_ok=True)
        file_path = os.path.join("data", "uploads", file.filename)
        with open(file_path, "wb") as f:
            f.write(await file.read())
            
        # Parse and normalize
        parsed_data = EriduDataParser.parse_file(file_path)
        
        # Save normalized dataset
        normalized_path = os.path.join("data", "uploads", f"norm_{file.filename}.json")
        with open(normalized_path, "w") as f:
            json.dump(parsed_data, f)
            
        dataset_id = Database.add_dataset(file.filename, len(parsed_data), normalized_path)
        
        return {"id": dataset_id, "row_count": len(parsed_data), "message": "Dataset processed successfully."}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@router.post("/jobs")
def create_job(
    base_model: str = Form(...),
    dataset_id: str = Form(...),
    epochs: int = Form(1),
    learning_rate: float = Form(2e-4),
    rank: int = Form(4),
    threads: int = Form(2)
):
    """Triggers a local CPU fine-tuning job."""
    dataset_meta = Database.get_dataset(dataset_id)
    if not dataset_meta:
        raise HTTPException(status_code=404, detail="Dataset not found.")
        
    with open(dataset_meta["path"], "r") as f:
        dataset = json.load(f)
        
    job_id = Database.create_job(base_model, dataset_id, epochs, learning_rate, rank, threads)
    
    # Start background process
    EriduTrainer.start_job(job_id, base_model, dataset, epochs, learning_rate, rank, threads)
    
    return {"job_id": job_id, "message": "Training job started."}

@router.get("/jobs")
def list_jobs():
    """Returns all tuning jobs with live progress."""
    return Database.list_jobs()

@router.get("/jobs/{job_id}")
def get_job(job_id: str):
    """Returns status of a specific job."""
    job = Database.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    return job

from pydantic import BaseModel
class MemoryPayload(BaseModel):
    text: str
    source: str = "ui_manual"
    
@router.post("/memory/ingest")
def ingest_memory(payload: MemoryPayload):
    from eridutuner.engine.memory import RagBuffer
    rag = RagBuffer(tier="short_term")
    rag.ingest(payload.text, source=payload.source)
    return {"message": "Memory ingested into short-term RAG buffer."}

class ChatPayload(BaseModel):
    query: str

@router.post("/chat")
def chat_with_gemma(payload: ChatPayload):
    from eridutuner.engine.overseer import GemmaSysadmin
    import sys
    import io
    old_stdout = sys.stdout
    sys.stdout = new_stdout = io.StringIO()
    try:
        # Load sysadmin without auth context for UI simplicity since it's local
        sysadmin = GemmaSysadmin()
        sysadmin.ask(payload.query)
    finally:
        sys.stdout = old_stdout
        
    return {"response": new_stdout.getvalue()}
