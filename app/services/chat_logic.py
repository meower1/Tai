from __future__ import annotations
import re
from typing import Any, Dict, List, Optional
from app.services.product_search import search_products, extract_product_feature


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

    # Scenario 1: Direct product mapping with code
    # Look for patterns like "کد D14" or specific product codes
    code_pattern = r"کد\s+([A-Za-z0-9]+)"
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

    # Scenario 2: Product feature extraction
    # Look for feature questions like "عرض ... چقدر است؟" or "قیمت ... چقدر است؟"
    feature_patterns = [
        r"عرض\s+.*?\s+چقدر\s+است",
        r"طول\s+.*?\s+چقدر\s+است",
        r"ابعاد\s+.*?\s+چقدر\s+است",
        r"اندازه\s+.*?\s+چقدر\s+است",
    ]

    for pattern in feature_patterns:
        if re.search(pattern, message):
            # Try to extract the feature value
            feature_value = extract_product_feature(message, "")
            if feature_value:
                return {
                    "message": feature_value,
                    "base_random_keys": None,
                    "member_random_keys": None,
                }
            else:
                return {
                    "message": "اطلاعات مورد نظر برای این محصول یافت نشد.",
                    "base_random_keys": None,
                    "member_random_keys": None,
                }

    # Scenario 3: Price queries
    price_patterns = [
        r"کمترین\s+قیمت.*?چقدر\s+است",
        r"قیمت.*?چقدر\s+است",
        r"چقدر\s+قیمت",
    ]

    for pattern in price_patterns:
        if re.search(pattern, message):
            # For now, return a placeholder - this would need shop/pricing data
            return {
                "message": "سیستم قیمت‌یابی هنوز پیاده‌سازی نشده است.",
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
