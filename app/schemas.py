from __future__ import annotations
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    """Represents a single chat message exchanged with Tai."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["text", "image"]
    content: str = Field(..., min_length=1)


class ChatRequest(BaseModel):
    """Incoming chat payload from the contest judge."""

    model_config = ConfigDict(extra="forbid")

    chat_id: str = Field(..., min_length=1)
    messages: List[ChatMessage] = Field(..., min_length=1)


class ChatResponse(BaseModel):
    """Outgoing chat response following contest requirements."""

    model_config = ConfigDict(extra="forbid")

    message: Optional[str] = None
    base_random_keys: Optional[List[str]] = None
    member_random_keys: Optional[List[str]] = None
    message_format: Optional[Literal["text", "markdown_table"]] = Field(
        default=None,
        description="Optional hint for rendering the message content format.",
    )


class ProductDocument(BaseModel):
    """Elasticsearch product document structure."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(..., description="Base random key identifier")
    english_name: Optional[str] = None
    persian_name: Optional[str] = None
    extra_features: Optional[Dict[str, Any]] = None
    extra_features_text: Optional[str] = None
    combined_text: Optional[str] = None
    category_id: Optional[str] = None
    brand_id: Optional[str] = None
    image_url: Optional[str] = None
    embedding_dimension: Optional[int] = None
    created_at: Optional[str] = None
    members: Optional[List[Dict[str, Any]]] = None


class SearchResult(BaseModel):
    """Product search result with timing information."""

    model_config = ConfigDict(extra="forbid")

    product_id: str = Field(..., description="Base random key")
    product_doc: ProductDocument
    timing_details: Dict[str, Any] = Field(default_factory=dict)
    confidence_score: Optional[float] = None
