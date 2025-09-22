from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional

from elasticsearch import Elasticsearch
import openai
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)


class ProductFeatureAgent:
    """Handles product feature Q&A using Elasticsearch context and OpenAI."""

    def __init__(self) -> None:
        self.es_client: Optional[Elasticsearch] = None
        self.openai_client: Optional[openai.OpenAI] = None
        self._setup_clients()

    def _setup_clients(self) -> None:
        es_host = os.getenv("ELASTICSEARCH_URL")
        es_user = os.getenv("ELASTICSEARCH_USERNAME")
        es_password = os.getenv("ELASTICSEARCH_PASSWORD")

        if es_host and es_user and es_password:
            self.es_client = Elasticsearch(
                hosts=[es_host],
                basic_auth=(es_user, es_password),
                verify_certs=False,
                ssl_show_warn=False,
                request_timeout=30,
                retry_on_timeout=True,
                max_retries=3,
            )
            logger.info("Elasticsearch client initialized for feature agent")
        elif es_host:
            self.es_client = Elasticsearch(es_host)
            logger.info(
                "Elasticsearch client initialized without auth for feature agent"
            )
        else:
            logger.warning("Elasticsearch URL not configured; feature answers disabled")

        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL")

        if api_key:
            self.openai_client = openai.OpenAI(
                api_key=api_key,
                base_url=base_url if base_url else None,
            )
            logger.info("OpenAI client initialized for feature agent")
        else:
            logger.warning("OPENAI_API_KEY not provided; feature answers disabled")

    def is_ready(self) -> bool:
        return self.es_client is not None and self.openai_client is not None

    def get_product_by_id(self, product_id: str) -> Optional[Dict[str, Any]]:
        if not self.es_client:
            logger.error("Elasticsearch client not initialized")
            return None

        try:
            index_name = os.getenv("ELASTICSEARCH_INDEX", "products_embeddings")
            result = self.es_client.get(index=index_name, id=product_id)
            source = result.get("_source")
            if not source:
                logger.warning("Product %s not found", product_id)
                return None
            source["id"] = product_id
            return source
        except Exception as exc:
            logger.error("Error retrieving product %s: %s", product_id, exc)
            return None

    def get_members_data(self, member_keys: List[str]) -> List[Dict[str, Any]]:
        if not self.es_client or not member_keys:
            return []

        try:
            index_name = os.getenv("ELASTICSEARCH_MEMBERS_INDEX", "members")
            query_body = {
                "query": {"terms": {"random_key": member_keys}},
                "size": len(member_keys),
                "sort": [{"price": {"order": "asc"}}],
            }
            result = self.es_client.search(index=index_name, body=query_body)
            hits = result.get("hits", {}).get("hits", [])
            return [hit.get("_source", {}) for hit in hits]
        except Exception as exc:
            logger.error("Error retrieving members data: %s", exc)
            return []

    def get_shops_lookup(self, shop_ids: List[str]) -> Dict[str, Dict[str, Any]]:
        if not self.es_client or not shop_ids:
            return {}

        try:
            index_name = os.getenv("ELASTICSEARCH_SHOPS_INDEX", "shops")
            query_body = {
                "query": {"terms": {"id": shop_ids}},
                "size": len(shop_ids),
            }
            result = self.es_client.search(index=index_name, body=query_body)
            hits = result.get("hits", {}).get("hits", [])
            return {
                source.get("id"): source
                for source in (hit.get("_source", {}) for hit in hits)
                if source.get("id")
            }
        except Exception as exc:
            logger.error("Error retrieving shops data: %s", exc)
            return {}

    def get_cities_lookup(self, city_ids: List[Any]) -> Dict[Any, Dict[str, Any]]:
        if not self.es_client or not city_ids:
            return {}

        try:
            index_name = os.getenv("ELASTICSEARCH_CITIES_INDEX", "cities")
            query_body = {
                "query": {"terms": {"id": city_ids}},
                "size": len(city_ids),
            }
            result = self.es_client.search(index=index_name, body=query_body)
            hits = result.get("hits", {}).get("hits", [])
            return {
                source.get("id"): source
                for source in (hit.get("_source", {}) for hit in hits)
                if source.get("id") is not None
            }
        except Exception as exc:
            logger.error("Error retrieving cities data: %s", exc)
            return {}

    def answer_product_question(self, product_id: str, query: str) -> Optional[str]:
        if not self.openai_client:
            logger.error("OpenAI client not initialized")
            return None

        record = self.get_product_by_id(product_id)
        if not record:
            return "Product not found."

        members_keys = record.get("members", [])
        members_data = self.get_members_data(members_keys)

        shop_ids = [
            member.get("shop_id") for member in members_data if member.get("shop_id")
        ]
        shops_lookup = self.get_shops_lookup(shop_ids)

        city_ids = [
            shops_lookup[shop_id].get("city_id")
            for shop_id in shops_lookup
            if shops_lookup[shop_id].get("city_id")
        ]
        cities_lookup = self.get_cities_lookup(city_ids)

        return self._product_agent_core(
            record, query, members_data, shops_lookup, cities_lookup
        )

    def _product_agent_core(
        self,
        record: Dict[str, Any],
        query: str,
        members: List[Dict[str, Any]],
        shops_lookup: Dict[str, Dict[str, Any]],
        cities_lookup: Dict[Any, Dict[str, Any]],
    ) -> str:
        extra_features = record.get("extra_features", "{}")
        if isinstance(extra_features, str):
            try:
                extra_features_dict = json.loads(extra_features)
            except Exception:
                extra_features_dict = {}
        elif isinstance(extra_features, dict):
            extra_features_dict = extra_features
        else:
            extra_features_dict = {}

        extra_features_str = "\n".join(
            f"- {key}: {value}" for key, value in extra_features_dict.items() if value
        )

        members_lines: List[str] = []
        unique_shop_ids = set()

        for member in members:
            shop_id = member.get("shop_id", "Unknown")
            price = member.get("price", "N/A")
            shop_info = shops_lookup.get(shop_id, {})
            has_warranty = shop_info.get("has_warranty", False)
            city_id = shop_info.get("city_id")
            city_name = "Unknown"

            if city_id is not None:
                city_info = cities_lookup.get(city_id, {})
                city_name = city_info.get("name", "Unknown")

            members_lines.append(
                f"- {shop_id}: {price} Toman, Warranty: {has_warranty}, City: {city_name}"
            )

            if shop_id != "Unknown":
                unique_shop_ids.add(shop_id)

        members_str = "\n".join(members_lines)
        unique_shop_count = len(unique_shop_ids)

        template = f"""You are a Persian product assistant specializing in answering questions about product features and seller information in natural Persian language.

Product Information:
- Name: {record.get("persian_name", "")}
- Extra Features:
{extra_features_str}
- Sellers:
{members_str}
- Number of unique seller stores: {unique_shop_count}

User Question: {query}

Response Rules:

1. FEATURE QUESTIONS (material, size, color, specifications, extra features):
   - Extract information from Extra Features data
   - Common mappings:
     * "تراکم" → look for "density" or "تراکم"
     * "متراژ" → look for "area", "size", or "متراژ"
     * "وضعیت" → look for "condition", "وضعیت", "نو", "دست دوم"
     * "جنس" → look for "material" or related fields
     * "ابعاد" → look for "dimensions", "size"
     * "وزن" → look for "weight"
     * "توان" → look for "power"
   
   - For single feature questions, respond naturally:
     * "جنس بدنه از X است" or just "X"
     * "حداکثر وزن قابل تحمل Y کیلوگرم است"
     * Include the numeric value in English (e.g., 120 not ۱۲۰)
   
   - For "ویژگی‌های اضافی" (extra features) questions:
     * List all available features naturally
     * Example: "از ویژگی‌های این محصول می‌توان به توان 1800 وات و سرعت 1200 دور در دقیقه اشاره کرد"
   
   - If information not available: "این اطلاعات در دسترس نیست"

2. PRICE QUESTIONS:
   - "کمترین قیمت": return "کمترین قیمت X تومان است" (X = lowest price in English numbers)
   - "بیشترین قیمت": return "بیشترین قیمت X تومان است" (X = highest price in English numbers)
   - "متوسط قیمت": return "متوسط قیمت X تومان است" (X = average in English numbers)

3. SELLER/SHOP COUNT QUESTIONS:
   - "چند فروشگاه": respond "X فروشگاه این محصول را عرضه می‌کنند"
   - "چند فروشگاه با ضمانت": respond "X فروشگاه با ضمانت دارد"
   - For specific cities: "X فروشگاه در [city name] این محصول را دارند"
   - For rating filters: count shops meeting criteria and respond naturally

4. YES/NO QUESTIONS (آیا):
   - Check if condition is met
   - If yes: "بله، X فروشنده [condition details]"
   - If no: "خیر، فروشنده‌ای با این شرایط وجود ندارد"

CRITICAL FORMATTING RULES:
- ALWAYS use natural Persian sentences, NOT JSON format
- Numeric values MUST be in English (123, not ۱۲۳)
- Keep responses concise but complete
- Match the question's tone (formal questions get formal answers)

Response Examples:

Q: "جنس بدنه از چیست؟"
A: "استیل ضد زنگ" OR "جنس بدنه استیل ضد زنگ است"

Q: "حداکثر وزن قابل تحمل چقدر است؟"
A: "حداکثر وزن قابل تحمل 120 کیلوگرم است"

Q: "ویژگی‌های اضافی چیست؟"
A: "این محصول دارای توان 1800 وات و سرعت چرخش 1200 دور در دقیقه است"

Q: "آیا فروشنده‌ای در اصفهان با امتیاز بالای 4.8 دارد؟"
A: "بله، 1 فروشنده با امتیاز بالای 4.8 در اصفهان دارد" OR "خیر، فروشنده‌ای با این شرایط وجود ندارد"

Q: "کمترین قیمت چقدر است؟"
A: "کمترین قیمت 275000 تومان است"

Remember: Your response must be in natural Persian language that users can understand directly, with English numbers for all numeric values."""

        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4.1-mini",
                messages=[{"role": "user", "content": template}],
                temperature=0,
            )
            return response.choices[0].message.content.strip()
        except Exception as exc:
            logger.error("Error in OpenAI feature Q&A: %s", exc)
            return "Sorry, I couldn't process your question at the moment."


_feature_agent: Optional[ProductFeatureAgent] = None


def get_feature_agent() -> ProductFeatureAgent:
    global _feature_agent
    if _feature_agent is None:
        _feature_agent = ProductFeatureAgent()
    return _feature_agent


def answer_product_question(product_id: str, query: str) -> Optional[str]:
    agent = get_feature_agent()
    return agent.answer_product_question(product_id, query)
