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

        template = f"""You are a product assistant. 
You will be given a product record with two types of information:

1. Extra Features → product specifications (e.g., color, size, material, etc.)
2. Sellers → list of seller stores and the prices they offer.

---
Product:
- Name: {record.get("persian_name", "")}
- Extra Features:
{extra_features_str}
- Sellers:
{members_str}

Number of unique seller stores: {unique_shop_count}

---
User Question: {query}

---
Instructions:
- If the question is about product features (like size, color, material, etc.), answer ONLY based on Extra Features, in natural language.
- questions regarding color can vary, for example how many colors does this product have whats the background color of this product
- example: لطفاً می‌توانید بفرمایید که رنگ پس‌زمینهٔ فرش ماشینی مدرن و پتینه کد 40108sn نقره ای سرمه ای فرش سیزان شامل چه رنگ‌هایی است؟
- If the question is about price or sellers (like "how much is it?" or "where to buy?"), answer ONLY with the numeric price (int or float). 
- example: میز جلو مبلی اسمردیس مدل J131 از چه موادی ساخته شده است؟
- example: این ست کابینت و روشویی دلفین مدل ZN-R13-W-6040 به همراه آینه و باکس در چند فروشگاه موجود است؟
- example: تراکم قالی فرش 1200 شانه برجسته نقشه برکه زمینه یاسی - 12 متری چقدر است؟
- Do not include currency symbols, text, or units. Just output the number.
- If the question is about how many stores have this product, answer based on the count of seller stores in members.
- If multiple prices exist, return the lowest price as a number.
- If the information is missing, reply: "This information is not available."
- Answers must be short and concise.
"""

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
