import os
import shutil
import logging
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from tempfile import NamedTemporaryFile
from pathlib import Path

# Import the ML modules lazily (MemoryManager will handle the actual VRAM allocation)
from models.medgemma_gen import ReportGenerator
from models.colpali_rag import ColPaliRAG
from models.clip_baseline import CLIPBaselineRAG

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI(title="Multimodal Chest X-Ray Intelligence API")

# Initialize handlers (Models will NOT load into GPU yet due to our MemoryManager architecture)
report_generator = ReportGenerator()
colpali_rag = ColPaliRAG()
clip_rag = CLIPBaselineRAG()

class QAQuery(BaseModel):
    query: str
    top_k: int = 1

@app.post("/api/generate-report")
async def generate_report(file: UploadFile = File(...)):
    """
    Accepts an X-ray image, triggers the CLIP zero-shot feature extraction,
    then cold-swaps to MedGemma to generate a structured medical report.
    """
    try:
        suffix = Path(file.filename).suffix
        with NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            shutil.copyfileobj(file.file, tmp)
            tmp_path = tmp.name
            
        logger.info(f"Processing uploaded image for report generation: {file.filename}")
        result = report_generator.generate_report(tmp_path)
        
        # Cleanup temp file
        os.remove(tmp_path)
        
        return result
    except Exception as e:
        logger.error(f"Report generation error: {e}")
        return {"error": str(e)}

@app.post("/api/qa/colpali")
def qa_colpali(query_obj: QAQuery):
    """
    ColPali RAG Pipeline: Performs MaxSim retrieval on CPU, then cold-swaps to MedGemma for generation.
    """
    try:
        logger.info(f"ColPali QA Request: '{query_obj.query}'")
        result = colpali_rag.ask_question(query_obj.query, top_k=query_obj.top_k)
        return result
    except Exception as e:
        import traceback
        logger.error(f"ColPali RAG error: {e}")
        logger.error(traceback.format_exc())
        return {"error": str(e) if str(e) else repr(e)}

@app.post("/api/qa/clip")
def qa_clip(query_obj: QAQuery):
    """
    CLIP Baseline RAG Pipeline: Performs Cosine Similarity retrieval on CPU, then cold-swaps to MedGemma.
    """
    try:
        logger.info(f"CLIP QA Request: '{query_obj.query}'")
        result = clip_rag.ask_question(query_obj.query, top_k=query_obj.top_k)
        return result
    except Exception as e:
        logger.error(f"CLIP RAG error: {e}")
        return {"error": str(e)}
