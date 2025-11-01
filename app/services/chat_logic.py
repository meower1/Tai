from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv

from app.services.image_object_identifier import ImageObjectIdentifier
from app.services.product_search import run_product_search
from app.services.interactive_assistant import get_interactive_assistant
from app.services.product_qna import get_feature_agent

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


FEATURE_KEY_LABELS: Dict[str, str] = {
    "stock_status": "وضعیت موجودی",
    "device_capacity": "ظرفیت",
    "power": "توان",
    "body_material": "جنس بدنه",
    "bowl_material": "جنس ظرف",
    "capacity": "ظرفیت",
    "color": "رنگ",
    "material": "جنس",
    "audience": "مخاطب",
    "size": "ابعاد",
}


def _escape_markdown_cell(value: Any) -> str:
    if value is None:
        return "—"

    text = str(value).strip()
    if not text:
        return "—"

    text = text.replace("\n", " ")
    text = text.replace("|", "\\|")
    # collapse repeated whitespace for consistent rendering
    text = re.sub(r"\s+", " ", text)
    return text


def _coerce_numeric_value(raw_value: Any) -> Optional[int]:
    if raw_value is None:
        return None

    if isinstance(raw_value, bool):
        return int(raw_value)

    if isinstance(raw_value, (int, float)):
        return int(round(raw_value))

    if isinstance(raw_value, str):
        digits = re.sub(r"[^0-9]", "", raw_value)
        if not digits:
            return None
        try:
            return int(digits)
        except ValueError:
            return None

    return None


def _summarize_price_and_sellers(
    feature_agent: Any,
    record: Dict[str, Any],
) -> tuple[Optional[str], Optional[str]]:
    if not feature_agent or not getattr(feature_agent, "es_client", None):
        return (None, None)

    members_field = record.get("members")
    member_keys: List[str] = []

    if isinstance(members_field, list):
        for entry in members_field:
            if isinstance(entry, str):
                member_keys.append(entry)
            elif isinstance(entry, dict):
                key = entry.get("random_key") or entry.get("member_key") or entry.get("id")
                if key:
                    member_keys.append(str(key))

    if not member_keys:
        return (None, None)

    try:
        members_data = feature_agent.get_members_data(member_keys)
    except Exception as exc:  # pragma: no cover - defensive guard
        logger.error("Failed to load member data for %s: %s", record.get("id"), exc)
        return (None, None)

    prices: List[int] = []
    seller_ids: set[str] = set()

    for member in members_data:
        price_value = _coerce_numeric_value(member.get("price"))
        if price_value is not None:
            prices.append(price_value)

        shop_id = member.get("shop_id")
        if shop_id is not None:
            seller_ids.add(str(shop_id))

    price_summary: Optional[str] = None
    if prices:
        min_price = min(prices)
        max_price = max(prices)
        if min_price == max_price:
            price_summary = f"قیمت: {min_price:,} تومان"
        else:
            price_summary = f"بازه قیمت: {min_price:,} تا {max_price:,} تومان"

    seller_summary = f"تعداد فروشندگان: {len(seller_ids)}" if seller_ids else None
    return (price_summary, seller_summary)


def _humanize_feature_key(raw_key: str) -> str:
    lowered = raw_key.strip().lower()
    if lowered in FEATURE_KEY_LABELS:
        return FEATURE_KEY_LABELS[lowered]
    normalized = lowered.replace("_", " ")
    return normalized


def _summarize_features(record: Dict[str, Any], limit: int = 2) -> Optional[str]:
    raw_features = record.get("extra_features")
    if not raw_features:
        return None

    if isinstance(raw_features, str):
        try:
            features = json.loads(raw_features)
        except Exception:
            return None
    elif isinstance(raw_features, dict):
        features = raw_features
    else:
        return None

    items: List[tuple[str, str]] = []
    for key, value in features.items():
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            cleaned = "، ".join(str(item).strip() for item in value if item)
        else:
            cleaned = str(value).strip()
        if not cleaned:
            continue
        items.append((str(key).strip(), cleaned))

    if not items:
        return None

    priority_keywords = (
        "brand",
        "برند",
        "model",
        "مدل",
        "color",
        "رنگ",
        "size",
        "سایز",
        "capacity",
        "ظرفیت",
        "material",
        "جنس",
    )

    prioritized: List[tuple[str, str]] = []
    others: List[tuple[str, str]] = []

    for key, cleaned in items:
        lowered = key.lower()
        if any(keyword in lowered for keyword in priority_keywords):
            prioritized.append((key, cleaned))
        else:
            others.append((key, cleaned))

    ordered = prioritized + others
    selection = ordered[:limit] if ordered else items[:limit]
    fragments = []
    for key, value in selection:
        label = _humanize_feature_key(key)
        fragments.append(f"{label}: {value}")
    return "؛ ".join(fragments)


def _extract_first_present(
    record: Dict[str, Any],
    keys: tuple[str, ...],
) -> Optional[str]:
    for key in keys:
        value = record.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def _collect_product_row(
    product: Dict[str, Any],
    feature_agent: Optional[Any],
) -> Optional[Dict[str, str]]:
    product_id = product.get("product_id")
    if not product_id:
        return None

    display_name = product.get("product_title") or str(product_id)
    details_parts: List[str] = []

    record: Optional[Dict[str, Any]] = None
    if feature_agent is not None and getattr(feature_agent, "es_client", None):
        try:
            record = feature_agent.get_product_by_id(product_id)
        except Exception as exc:  # pragma: no cover - defensive logging
            logger.error("Failed to fetch product record %s: %s", product_id, exc)
            record = None

    if record:
        display_name = (
            record.get("persian_name")
            or record.get("english_name")
            or display_name
        )

        brand = _extract_first_present(
            record,
            ("brand_name", "brand_title", "brand", "brand_persian_name"),
        )
        if brand:
            details_parts.append(f"برند: {brand}")

        category = _extract_first_present(
            record,
            ("category_name", "category_title"),
        )
        if category:
            details_parts.append(f"دسته‌بندی: {category}")

        price_summary, seller_summary = _summarize_price_and_sellers(feature_agent, record)
        if price_summary:
            details_parts.append(price_summary)
        if seller_summary:
            details_parts.append(seller_summary)

        feature_summary = _summarize_features(record)
        if feature_summary:
            details_parts.append(f"ویژگی‌ها: {feature_summary}")

    details_text = " • ".join(details_parts) if details_parts else "—"

    return {
        "name": _escape_markdown_cell(display_name),
        "id": _escape_markdown_cell(product_id),
        "details": _escape_markdown_cell(details_text),
    }


def _build_products_markdown(search_result: Dict[str, Any]) -> Optional[str]:
    products = search_result.get("products") or []
    if not products:
        return None

    try:
        feature_agent = get_feature_agent()
    except Exception as exc:  # pragma: no cover - defensive guard
        logger.error("Failed to initialize feature agent: %s", exc)
        feature_agent = None

    rows: List[Dict[str, str]] = []
    for index, product in enumerate(products[:3], start=1):
        row = _collect_product_row(product, feature_agent)
        if row:
            row["index"] = _escape_markdown_cell(index)
            rows.append(row)

    if not rows:
        return None

    header = (
        "| ردیف | نام محصول | شناسه محصول | جزئیات کلیدی |\n"
        "| --- | --- | --- | --- |\n"
    )
    body_lines = [
        f"| {row['index']} | {row['name']} | `{row['id']}` | {row['details']} |"
        for row in rows
    ]
    body = "\n".join(body_lines)

    return "محصولات پیدا شده بر اساس میزان دقت:\n\n" + header + body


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

    if result.get("message") is None:
        table_message = _build_products_markdown(search_result)
        if table_message:
            result["message"] = table_message
            result["message_format"] = "markdown_table"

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
