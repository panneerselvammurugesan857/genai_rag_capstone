from pydantic import BaseModel, Field, model_validator
from typing import List, Optional


class RetrievedChunk(BaseModel):
    source: Optional[str]
    page: Optional[int]
    chunk_id: Optional[int]
    page_content: str


class RAGResponse(BaseModel):
    answer: str
    citations: List[str]
    confidence_score: float = Field(description="Confidence score between 0 and 1", ge=0, le=1, default=0.0)
    @model_validator(mode="after")
    def check_confidence_score(cls, values):
        score = values.confidence_score
        #if (0.0 <= score <= 1.0):
        if not (0.0 <= score <= 1.0):
            raise ValueError("confidence_score must be between 0 and 1")
        return values

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1)
    top_k: int = 4
