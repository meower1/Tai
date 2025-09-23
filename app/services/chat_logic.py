from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

from app.services.product_search import run_product_search

load_dotenv()

MAX_RESULTS = 10


def extract_last_text_message(messages: List[Dict[str, Any]]) -> Optional[str]:
    for message in reversed(messages):
        if message.get("type") != "text":
            continue
        content = message.get("content")
        if isinstance(content, str):
            return content.strip()
    return None


def parse_command_from_message(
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

    search_result = run_product_search(message, top_k=3)

    response_message = search_result.get("message")
    base_keys = search_result.get("base_random_keys", []) or []
    member_keys = search_result.get("member_random_keys", []) or []

    if base_keys:
        base_keys = base_keys[:MAX_RESULTS]
    if member_keys:
        member_keys = member_keys[:MAX_RESULTS]

    if not response_message and not base_keys and not member_keys:
        return {
            "message": "Tai هنوز برای این درخواست سناریوی بعدی را پیاده‌سازی نکرده است.",
            "base_random_keys": None,
            "member_random_keys": None,
        }

    # Build the standard response
    result = {
        "message": response_message,
        "base_random_keys": base_keys if base_keys else None,
        "member_random_keys": member_keys if member_keys else None,
    }

    # Add debug information if DEBUG mode is enabled
    if os.getenv("DEBUG", "false").lower() in ("true", "1", "yes", "on"):
        result["debug_info"] = {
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
        }

    return result


def build_chat_response(chat_id: str, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    last_text = extract_last_text_message(messages)
    payload = parse_command_from_message(last_text)
    return payload
