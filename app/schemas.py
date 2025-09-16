from __future__ import annotations

from typing import List, Literal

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
