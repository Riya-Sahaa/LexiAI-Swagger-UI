from pathlib import Path
from uuid import uuid4

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.database import Document, get_db, init_db
from app.schemas import DocumentOut, QueryRequest, QueryResponse, SearchRequest, SearchResponse, SummaryResponse
from app.services import generate_answer, generate_summary, get_vector_store
from app.text import SUPPORTED_EXTENSIONS, chunk_text, extract_text

app = FastAPI(title="LexiAI", version="0.1.0", description="Source-grounded legal document search and RAG assistant.")


@app.on_event("startup")
def startup() -> None:
    init_db()

@app.get("/")
def home():
    return {"message": "Welcome to LexiAI!"}

@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/documents", response_model=DocumentOut, status_code=status.HTTP_201_CREATED)
async def upload_document(file: UploadFile = File(...), db: Session = Depends(get_db)):
    filename = Path(file.filename or "document").name
    if Path(filename).suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise HTTPException(415, "Only PDF, DOCX, and TXT files are supported.")
    content = await file.read()
    if len(content) > get_settings().max_upload_mb * 1024 * 1024:
        raise HTTPException(413, "File exceeds the configured upload limit.")
    try:
        chunks = chunk_text(extract_text(content, filename))
    except Exception as exc:
        raise HTTPException(422, f"Could not extract document text: {exc}") from exc
    if not chunks:
        raise HTTPException(422, "No readable text was found in this document.")
    document = Document(filename=filename, content_type=file.content_type or "application/octet-stream", chunk_count=len(chunks))
    db.add(document)
    db.commit()
    db.refresh(document)
    try:
        (get_settings().upload_dir / f"{document.id}_{filename}").write_bytes(content)
        get_vector_store().add(document.id, filename, chunks)
    except Exception as exc:
        db.delete(document)
        db.commit()
        raise HTTPException(500, f"Indexing failed: {exc}") from exc
    return document


@app.get("/documents", response_model=list[DocumentOut])
def list_documents(db: Session = Depends(get_db)):
    return db.scalars(select(Document).order_by(Document.created_at.desc())).all()


@app.delete("/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_document(document_id: str, db: Session = Depends(get_db)):
    document = db.get(Document, document_id)
    if not document:
        raise HTTPException(404, "Document not found.")
    get_vector_store().delete_document(document_id)
    for stored in get_settings().upload_dir.glob(f"{document_id}_*"):
        stored.unlink(missing_ok=True)
    db.delete(document)
    db.commit()


@app.post("/search", response_model=SearchResponse)
def search(request: SearchRequest):
    return SearchResponse(results=get_vector_store().search(request.query, request.limit, request.document_id))


@app.post("/query", response_model=QueryResponse)
def query(request: QueryRequest):
    sources = get_vector_store().search(request.question, request.limit, request.document_id)
    answer, llm_used = generate_answer(request.question, sources)
    return QueryResponse(answer=answer, sources=sources, llm_used=llm_used)


@app.post("/documents/{document_id}/summary", response_model=SummaryResponse)
def summarize(document_id: str, db: Session = Depends(get_db)):
    if not db.get(Document, document_id):
        raise HTTPException(404, "Document not found.")
    sources = get_vector_store().search("key obligations dates termination payment liability", 12, document_id)
    summary, llm_used = generate_summary(sources)
    return SummaryResponse(summary=summary, sources=sources, llm_used=llm_used)
