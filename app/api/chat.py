from __future__ import annotations
from typing import Any, Dict
from fastapi import APIRouter
from app.schemas import ChatRequest
from app.services.chat_logic import build_chat_response

router = APIRouter()


# @router.post("/chat")
# async def chat_endpoint(chat_request: ChatRequest) -> Dict[str, Any]:
#     messages = [message.model_dump() for message in chat_request.messages]
#     return build_chat_response(chat_request.chat_id, messages)
