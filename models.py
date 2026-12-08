from pydantic import BaseModel, Field

class ChatRequest(BaseModel):
    question: str = Field(min_length=2, max_length=4000)

class Citation(BaseModel):
    source_id: str
    document_id: str
    source: str
    page: int | None = None

class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]
    retrieved_chunks: int

class IngestResponse(BaseModel):
    document_id: str
    filename: str
    chunks_indexed: int
