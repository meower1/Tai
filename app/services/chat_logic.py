from __future__ import annotations
import re
from typing import Any, Dict, List, Optional
from app.services.product_search import (
    search_products,
    get_product_with_members,
    get_product_with_enhanced_members,
)
from app.services.product_qna import (
    answer_product_question,
    is_feature_or_price_question,
)


MAX_RESULTS = 10


def extract_last_text_message(messages: List[Dict[str, Any]]) -> Optional[str]:
    """Return the latest text message content in the chat history."""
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
    """Handle the sanity-check scenarios and product search scenarios required by the contest."""
    if message is None:
        return {
            "message": "پیام متنی معتبری در درخواست پیدا نشد.",
            "base_random_keys": None,
            "member_random_keys": None,
        }

    lowered = message.lower()

    # Scenario 0: Sanity checks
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

    # Scenario 2 & 3: AI-based feature/price extraction and shop queries (HIGH PRIORITY)
    # Check this FIRST before code-based product search
    if is_feature_or_price_question(message):
        # Find the relevant product using AI-enhanced search
        base_random_keys, error_message = search_products(message, 1)
        if base_random_keys and len(base_random_keys) > 0:
            product_id = base_random_keys[0]

            # Get product details with ENHANCED members data including city and warranty info
            product_data, members_data = get_product_with_enhanced_members(product_id)

            if product_data:
                # Use AI QnA agent to answer the specific question
                answer = answer_product_question(product_data, members_data, message)

                if answer and answer != "This information is not available.":
                    return {
                        "message": answer,
                        "base_random_keys": None,
                        "member_random_keys": None,
                    }
                else:
                    return {
                        "message": "اطلاعات مورد نظر برای این محصول یافت نشد.",
                        "base_random_keys": None,
                        "member_random_keys": None,
                    }
            else:
                return {
                    "message": "محصول مورد نظر یافت نشد.",
                    "base_random_keys": None,
                    "member_random_keys": None,
                }
        elif error_message:
            return {
                "message": error_message,
                "base_random_keys": None,
                "member_random_keys": None,
            }

    # Scenario 1: Direct product mapping with code (handles both English and Persian digits)
    # Look for patterns like "کد D14" or "کد ۰۱۰۸"
    code_pattern = r"کد\s+([A-Za-z0-9۰-۹]+)"
    code_match = re.search(code_pattern, message)
    if code_match:
        # This is a direct product request with a code
        base_random_keys, error_message = search_products(message, MAX_RESULTS)
        if base_random_keys:
            return {
                "message": None,
                "base_random_keys": base_random_keys[:MAX_RESULTS],
                "member_random_keys": None,
            }
        elif error_message:
            return {
                "message": error_message,
                "base_random_keys": None,
                "member_random_keys": None,
            }

    # General product search - catch all for product queries
    # Check if message contains Persian product-related keywords
    product_keywords = [
        "محصول",
        "کالا",
        "خرید",
        "فروش",
        "میخوام",
        "می‌خوام",
        "نیاز دارم",
        "تهیه کنید",
        "پیدا کن",
        "جستجو",
        "دنبال",
        "لطفاً",
        "لطفا",
    ]

    if any(keyword in message for keyword in product_keywords):
        base_random_keys, error_message = search_products(message, MAX_RESULTS)
        if base_random_keys:
            return {
                "message": None,
                "base_random_keys": base_random_keys[:MAX_RESULTS],
                "member_random_keys": None,
            }
        elif error_message:
            return {
                "message": error_message,
                "base_random_keys": None,
                "member_random_keys": None,
            }

    return {
        "message": "Tai هنوز برای این درخواست سناریوی بعدی را پیاده‌سازی نکرده است.",
        "base_random_keys": None,
        "member_random_keys": None,
    }


def build_chat_response(chat_id: str, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Generate a response payload for the /chat endpoint."""
    last_text = extract_last_text_message(messages)
    payload = parse_command_from_message(last_text)
    return payload
