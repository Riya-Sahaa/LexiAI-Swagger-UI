from datetime import datetime

from pydantic import BaseModel, Field


class DocumentOut(BaseModel):
    id: str
    filename: str
    content_type: str
    chunk_count: int
    created_at: datetime

    model_config = {"from_attributes": True}


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=2000)
    document_id: str | None = None
    limit: int = Field(default=5, ge=1, le=20)


class Source(BaseModel):
    document_id: str
    filename: str
    chunk_index: int
    text: str
    distance: float | None = None


class SearchResponse(BaseModel):
    results: list[Source]


class QueryRequest(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    document_id: str | None = None
    limit: int = Field(default=5, ge=1, le=20)


class QueryResponse(BaseModel):
    answer: str
    sources: list[Source]
    llm_used: bool


class SummaryResponse(BaseModel):
    summary: str
    sources: list[Source]
    llm_used: bool
