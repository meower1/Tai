from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

from app.services.image_object_identifier import ImageObjectIdentifier
from app.services.product_search import run_product_search
from app.services.interactive_assistant import get_interactive_assistant

MAX_RESULTS = 10


load_dotenv()

logger = logging.getLogger(__name__)

_image_identifier: Optional[ImageObjectIdentifier] = None


def extract_last_text_message(messages: List[Dict[str, Any]]) -> Optional[str]:
    for message in reversed(messages):
        if message.get("type") != "text":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content.strip()
    return None


def extract_last_image_message(messages: List[Dict[str, Any]]) -> Optional[str]:
    for message in reversed(messages):
        if message.get("type") != "image":
            continue
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()
    return None


def get_image_identifier() -> Optional[ImageObjectIdentifier]:
    global _image_identifier
    if _image_identifier is not None:
        return _image_identifier

    api_key = os.getenv("IMAGE_IDENTIFIER_API_KEY") or os.getenv("GITHUB_TOKEN")
    if not api_key:
        logger.warning("Image object identifier requires an API key but none was provided")
        return None

    base_url = os.getenv("IMAGE_IDENTIFIER_BASE_URL") or os.getenv("GITHUB_MODELS_BASE_URL", "https://models.github.ai/inference")
    model = os.getenv("IMAGE_IDENTIFIER_MODEL") or os.getenv("GITHUB_CHAT_MODEL_MINI", "openai/gpt-4.1-mini")

    try:
        _image_identifier = ImageObjectIdentifier(
            api_key=api_key,
            base_url=base_url,
            model=model,
        )
    except Exception as exc:
        logger.error("Failed to initialize image identifier: %s", exc)
        return None

    return _image_identifier


def _prepare_search_response(
    search_result: Dict[str, Any],
    base_limit: int = MAX_RESULTS,
) -> Dict[str, Any]:
    response_message = search_result.get("message")
    base_keys = search_result.get("base_random_keys", []) or []
    member_keys = search_result.get("member_random_keys", []) or []

    if base_keys:
        base_keys = base_keys[:base_limit]
    if member_keys:
        member_keys = member_keys[:MAX_RESULTS]

    if not response_message and not base_keys and not member_keys:
        return {
            "message": "Tai هنوز برای این درخواست سناریوی بعدی را پیاده‌سازی نکرده است.",
            "base_random_keys": None,
            "member_random_keys": None,
        }

    result: Dict[str, Any] = {
        "message": response_message,
        "base_random_keys": base_keys if base_keys else None,
        "member_random_keys": member_keys if member_keys else None,
    }

    if os.getenv("DEBUG", "false").lower() in ("true", "1", "yes", "on"):
        debug_info: Dict[str, Any] = {
            "asked_extra_features": search_result.get("asked_extra_features", False),
            "contains_product_code": search_result.get("contains_product_code", False),
            "cleaned_query": search_result.get("cleaned_query", ""),
            "top_product_id": search_result.get("top_product_id"),
            "products": search_result.get("products", []),
            "vector_search_details": {
                "raw_products_count": len(search_result.get("products", [])),
                "products_with_debug": [
                    p for p in search_result.get("products", []) if "_debug_score" in p
                ],
            },
            "compares_products": search_result.get("compares_products", False),
            "compared_products": search_result.get("compared_products", []),
            "product_compare": search_result.get("comparison_debug"),
            "refinement_applied": search_result.get("contains_product_code", False)
            and search_result.get("products", []),
            "interactive_question": search_result.get("interactive_question", False),
        }

        related_entities = search_result.get("debug_related_entities")
        if related_entities:
            debug_info["related_entities"] = related_entities

        result["debug_info"] = debug_info

    return result


def parse_command_from_message(
    chat_id: str,
    messages: List[Dict[str, Any]],
    message: Optional[str],
) -> Dict[str, Optional[List[str]]]:
    if message is None:
        return {
            "message": "پیام متنی معتبری در درخواست پیدا نشد.",
            "base_random_keys": None,
            "member_random_keys": None,
        }

    lowered = message.lower()

    if lowered == "ping":
        return {"message": "pong", "base_random_keys": None, "member_random_keys": None}

    base_prefix = "return base random key:"
    if lowered.startswith(base_prefix):
        key = message[len(base_prefix) :].strip()
        if not key:
            return {
                "message": "کلید محصول پایه در پیام مشخص نشده است.",
                "base_random_keys": None,
                "member_random_keys": None,
            }
        return {
            "message": None,
            "base_random_keys": [key][:MAX_RESULTS],
            "member_random_keys": None,
        }

    member_prefix = "return member random key:"
    if lowered.startswith(member_prefix):
        key = message[len(member_prefix) :].strip()
        if not key:
            return {
                "message": "کلید محصول فروشنده در پیام مشخص نشده است.",
                "base_random_keys": None,
                "member_random_keys": None,
            }
        return {
            "message": None,
            "base_random_keys": None,
            "member_random_keys": [key][:MAX_RESULTS],
        }

    interactive_agent = get_interactive_assistant()
    if interactive_agent.is_ready():
        try:
            if interactive_agent.has_active_state(chat_id) or interactive_agent.needs_interactive_assistance(message):
                return interactive_agent.handle_conversation_turn(chat_id, message, messages)
        except Exception as exc:
            logger.error("Interactive assistant flow failed: %s", exc)

    search_result = run_product_search(message, top_k=3)
    return _prepare_search_response(search_result)


def handle_image_flow(
    messages: List[Dict[str, Any]], image_content: Optional[str]
) -> Dict[str, Any]:
    if not image_content:
        return {
            "message": "تصویر معتبری در درخواست پیدا نشد.",
            "base_random_keys": None,
            "member_random_keys": None,
        }

    identifier = get_image_identifier()
    if identifier is None:
        return {
            "message": "سرویس تشخیص تصویر در دسترس نیست.",
            "base_random_keys": None,
            "member_random_keys": None,
        }

    user_query = extract_last_text_message(messages) or ""

    result, intent = identifier.process_user_query(image_content, user_query)

    if intent == "search_query":
        keys = result
        return {
            "message": None,
            "base_random_keys": [keys] if keys else [],
            "member_random_keys": None,
        }

    if intent == "object_identification":
        return {
            "message": result or "شیء نامشخص",
            "base_random_keys": None,
            "member_random_keys": None,
        }

    return {
        "message": result or "نتوانستیم درخواست تصویری را پردازش کنیم.",
        "base_random_keys": None,
        "member_random_keys": None,
    }


def build_chat_response(chat_id: str, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    image_content = extract_last_image_message(messages)
    if image_content:
        return handle_image_flow(messages, image_content)

    last_text = extract_last_text_message(messages)
    payload = parse_command_from_message(chat_id, messages, last_text)
    return payload
