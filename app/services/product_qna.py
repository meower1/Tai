from __future__ import annotations
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

import openai

logger = logging.getLogger(__name__)


def get_openai_client() -> Optional[openai.OpenAI]:
    """Get OpenAI client for QnA functionality."""
    api_key = os.getenv(
        "OPENAI_API_KEY", "trb-5e5dbed606284c68df-d9cc-401b-8fb5-dabe83edbcf8"
    )
    base_url = os.getenv("OPENAI_BASE_URL", "https://turbo.torob.com/v1")

    try:
        if base_url:
            return openai.OpenAI(api_key=api_key, base_url=base_url)
        else:
            return openai.OpenAI(api_key=api_key)
    except Exception as e:
        logger.error(f"Failed to initialize OpenAI client: {e}")
        return None


def prepare_extra_features_text(extra_features: Any) -> str:
    """Convert extra_features to formatted string."""
    if not extra_features:
        return ""

    # If it's a JSON string, parse it
    if isinstance(extra_features, str):
        try:
            extra_features_dict = json.loads(extra_features)
        except Exception:
            extra_features_dict = {}
    else:
        extra_features_dict = extra_features

    # Format as bullet points
    return "\n".join(
        f"- {key}: {value}" for key, value in extra_features_dict.items() if value
    )


def prepare_enhanced_members_text(
    members_data: List[Dict[str, Any]], query: str = ""
) -> str:
    """Convert enhanced members data to formatted string with city and warranty info."""
    if not members_data:
        return ""

    members_lines = []
    for member in members_data:
        shop_id = member.get("shop_id", "Unknown")
        price = member.get("price", "N/A")
        has_warranty = member.get("has_warranty", False)
        city_name = member.get("city_name", "Unknown")

        warranty_text = "با گارانتی" if has_warranty else "بدون گارانتی"

        if price != "N/A":
            members_lines.append(
                f"- {shop_id}: {price} Toman, {warranty_text}, شهر: {city_name}"
            )
        else:
            members_lines.append(
                f"- {shop_id}: قیمت موجود نیست, {warranty_text}, شهر: {city_name}"
            )

    return "\n".join(members_lines)


def filter_members_by_city(
    members_data: List[Dict[str, Any]], city_name: str
) -> List[Dict[str, Any]]:
    """Filter members data by specific city name."""
    if not city_name or not members_data:
        return members_data

    # Normalize city name for comparison
    city_name_normalized = city_name.strip()

    filtered_members = []
    for member in members_data:
        member_city = member.get("city_name", "")
        if city_name_normalized in member_city or member_city in city_name_normalized:
            filtered_members.append(member)

    return filtered_members


def count_shops_with_warranty(members_data: List[Dict[str, Any]]) -> int:
    """Count unique shops that offer warranty for this product."""
    warranty_shops = set()
    for member in members_data:
        if member.get("has_warranty", False):
            warranty_shops.add(member.get("shop_id"))
    return len(warranty_shops)


def count_unique_shops(members_data: List[Dict[str, Any]]) -> int:
    """Count unique shops that have this product."""
    unique_shops = set()
    for member in members_data:
        shop_id = member.get("shop_id")
        if shop_id:
            unique_shops.add(shop_id)
    return len(unique_shops)


def detect_city_in_query(query: str) -> Optional[str]:
    """Extract city name from query using common patterns."""
    import re

    # Pattern for "در شهر X" or "در X"
    city_patterns = [
        r"در شهر ([^\s]+)",
        r"شهر ([^\s]+)",
        r"در ([^\s]+) چقدر",
        r"در ([^\s]+) است",
    ]

    for pattern in city_patterns:
        match = re.search(pattern, query)
        if match:
            return match.group(1).strip()

    return None


def answer_product_question(
    product_data: Dict[str, Any],
    members_data: List[Dict[str, Any]],
    query: str,
    model: str = "gpt-4.1-mini",
    temperature: float = 0.1,
) -> Optional[str]:
    """
    Answer questions about product features, pricing, city-specific queries, and shop counts using LLM.

    Args:
        product_data: Product information from Elasticsearch
        members_data: Enhanced shop pricing information with city and warranty data
        query: User's question
        model: OpenAI model to use
        temperature: Model temperature

    Returns:
        Answer string or None if error
    """
    logger.debug(f"[DEBUG] answer_product_question for query: '{query}'")

    client = get_openai_client()
    if not client:
        logger.error("No OpenAI client available for product QnA")
        return None

    try:
        # Prepare product information
        persian_name = product_data.get("persian_name", "")
        extra_features_text = prepare_extra_features_text(
            product_data.get("extra_features", {})
        )

        # Detect if query is asking about a specific city
        city_in_query = detect_city_in_query(query)

        # Filter members by city if city is specified in query
        filtered_members = members_data
        if city_in_query:
            filtered_members = filter_members_by_city(members_data, city_in_query)
            logger.debug(
                f"[DEBUG] Filtered members by city '{city_in_query}': {len(filtered_members)} members"
            )

        # Prepare enhanced members text with city and warranty info
        members_text = prepare_enhanced_members_text(filtered_members, query)

        # Calculate shop counts
        total_shop_count = count_unique_shops(filtered_members)
        warranty_shop_count = count_shops_with_warranty(filtered_members)

        logger.debug(f"[DEBUG] Product: {persian_name}")
        logger.debug(f"[DEBUG] Total members: {len(members_data)}")
        logger.debug(f"[DEBUG] Filtered members: {len(filtered_members)}")
        logger.debug(f"[DEBUG] Total shop count: {total_shop_count}")
        logger.debug(f"[DEBUG] Warranty shop count: {warranty_shop_count}")
        logger.debug(f"[DEBUG] Members text preview: {members_text[:200]}...")

        # Create enhanced prompt template
        prompt = f"""
You are a product assistant. 
You will be given a product record with two types of information:

1. Extra Features → product specifications (e.g., color, size, material, etc.)
2. Sellers → list of sellers and the prices they offer with warranty and city information.

---
Product:
- Name: {persian_name}
- Extra Features:
{extra_features_text}
- Sellers:
{members_text}

Number of unique seller stores: {total_shop_count}
Number of stores with warranty: {warranty_shop_count}

---
User Question: {query}

---
Instructions:
- If the question is about product features (like size, color, material, etc.), answer ONLY based on Extra Features, in natural language.
- If the question is about price or sellers (like "how much is it?" or "where to buy?"), answer ONLY with the numeric price (int or float). 
  Do not include currency symbols, text, or units. Just output the number.
- If the question is about city-specific pricing (like "price in Tehran"), use only sellers from that city and return the lowest price as a number.
- If the question is about shop count (like "how many shops?" or "چند فروشگاه"), return ONLY the number: {total_shop_count}
- If the question is about warranty shops (like "با گارانتی" or "with warranty"), return ONLY the number: {warranty_shop_count}
- If multiple prices exist, return the lowest price as a number.
- If the information is missing, reply: "This information is not available."
- Answers must be short and concise.
- IMPORTANT: If you see shop count numbers provided above, use them directly for counting questions.
"""

        logger.debug(
            f"[DEBUG] Sending enhanced prompt to OpenAI, length: {len(prompt)} chars"
        )

        # Call OpenAI API
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        )

        result = (
            response.choices[0].message.content.strip()
            if response.choices[0].message.content
            else ""
        )

        logger.debug(f"[DEBUG] OpenAI response: '{result}'")
        return result

    except Exception as e:
        logger.error(f"Error in answer_product_question: {e}")
        return None


def is_feature_or_price_question(query: str) -> bool:
    """
    Detect if a query is asking about specific product features, pricing, city-specific queries,
    shop counts, or warranty or guarantee information.

    Returns True if it's a detailed question about an already found product,
    False if it's a general product search query.
    """
    logger.debug(f"[DEBUG] is_feature_or_price_question: '{query}'")

    # First check if this is a product acquisition/search request
    # These should NOT be treated as feature/price questions
    acquisition_patterns = [
        "دنبال خرید",
        "می‌خوام",
        "میخوام",
        "میخواهم",
        "نیاز دارم",
        "لطفاً.*تهیه کنید",
        "لطفا.*تهیه کنید",
        "برای من.*کنید",
        "پیدا کن",
        "بیابید",
        "برایم.*کن",
        "من.*هستم",
    ]

    for pattern in acquisition_patterns:
        if re.search(pattern, query):
            logger.debug(f"[DEBUG] Found acquisition pattern: {pattern}")
            return False

    # Keywords that indicate SPECIFIC feature/price/city/shop questions about already known products
    specific_question_keywords = [
        # Feature questions - specific attributes
        "عرض.*چقدر است",
        "طول.*چقدر است",
        "ابعاد.*چقدر است",
        "اندازه.*چقدر است",
        "رنگ.*چیست",
        "جنس.*چیست",
        "مواد.*چیست",
        "ویژگی.*چیست",
        "مشخصات.*چیست",
        # Price questions - asking about cost of specific item
        "قیمت.*چقدر است",
        "کمترین قیمت.*چقدر است",
        "قیمت متوسط.*چقدر است",
        "چقدر قیمت",
        "هزینه.*چقدر",
        "چند تومان است",
        # City-specific price questions
        "قیمت.*در شهر",
        "در شهر.*قیمت",
        "در.*چقدر است",
        "قیمت.*در.*شهر",
        # Shop questions - where to buy specific item
        "کجا بخرم",
        "کدام فروشگاه",
        "چه فروشگاهی",
        # Shop count questions - how many shops have this item
        "چند فروشگاه.*موجود است",
        "چند فروشگاه.*دارد",
        "در چند فروشگاه.*موجود",
        "این محصول چند فروشگاه دارد",
        "چند فروشگاه.*عرضه",
        "تعداد فروشگاه",
        "چندتا فروشگاه",
        # Warranty shop questions
        "چند فروشگاه.*گارانتی",
        "چند فروشگاه.*ضمانت",
        "با گارانتی.*چند فروشگاه",
        "با ضمانت.*چند فروشگاه",
        "گارانتی.*موجود است",
        "ضمانت.*موجود است",
    ]

    # Check if query contains specific question patterns
    for pattern in specific_question_keywords:
        if re.search(pattern, query):
            logger.debug(f"[DEBUG] Found specific question pattern: {pattern}")
            return True

    # Additional check: pure interrogative questions about attributes
    # These are questions that ask "what/how much/where" about specific attributes
    if re.search(r"(چقدر|چند|چگونه|چطور|کدام|کجا|چه)\s+(است|می‌باشد|میباشد)", query):
        logger.debug("[DEBUG] Found interrogative question pattern")
        return True

    logger.debug("[DEBUG] No feature/price/city/shop question patterns found")
    return False
