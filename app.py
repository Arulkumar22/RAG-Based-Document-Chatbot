import logging
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.requests import Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from config import get_settings
from models import ChatRequest, ChatResponse, IngestResponse
from rag_service import RAGService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)
settings = get_settings()
rag = RAGService()

app = FastAPI(title="Document Q&A - RAG Chatbot", version="1.0.0")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        request=request, name="index.html", context={}
    )

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/api/documents/upload", response_model=IngestResponse)
async def upload_document(file: UploadFile = File(...)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Only {sorted(ALLOWED_EXTENSIONS)} files are allowed.",
        )

    contents = await file.read()
    max_bytes = settings.max_upload_mb * 1024 * 1024
    if len(contents) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds {settings.max_upload_mb} MB.",
        )

    temp_path = UPLOAD_DIR / f"{uuid.uuid4().hex}{suffix}"
    try:
        temp_path.write_bytes(contents)
        document_id, chunks = rag.ingest(path=temp_path, file_bytes=contents)
        return IngestResponse(
            document_id=document_id,
            filename=file.filename or temp_path.name,
            chunks_indexed=chunks,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logging.exception("Document ingestion failed")
        raise HTTPException(status_code=500, detail="Ingestion failed") from exc
    finally:
        temp_path.unlink(missing_ok=True)

@app.post("/api/chat", response_model=ChatResponse)
def chat(payload: ChatRequest):
    try:
        return rag.answer(question=payload.question)
    except Exception as exc:
        logging.exception("Chat request failed")
        raise HTTPException(status_code=500, detail="RAG request failed") from exc

@app.delete("/api/documents/{document_id}")
def delete_document(document_id: str):
    try:
        rag.delete_document(document_id)
        return {"deleted": True, "document_id": document_id}
    except Exception as exc:
        logging.exception("Delete failed")
        raise HTTPException(status_code=500, detail="Delete failed") from exc

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
