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

    def get_shops_lookup(self, shop_ids: List[Any]) -> Dict[str, Dict[str, Any]]:
        if not self.es_client or not shop_ids:
            return {}

        try:
            index_name = os.getenv("ELASTICSEARCH_SHOPS_INDEX", "shops")
            normalized_ids: List[Any] = []
            seen_ids: set[Any] = set()

            for value in shop_ids:
                if value is None:
                    continue

                if value not in seen_ids:
                    normalized_ids.append(value)
                    seen_ids.add(value)

                if not isinstance(value, str):
                    str_value = str(value)
                    if str_value not in seen_ids:
                        normalized_ids.append(str_value)
                        seen_ids.add(str_value)

            if not normalized_ids:
                return {}

            query_body = {
                "query": {"terms": {"id": normalized_ids}},
                "size": len(normalized_ids),
            }
            result = self.es_client.search(index=index_name, body=query_body)
            hits = result.get("hits", {}).get("hits", [])
            lookup: Dict[str, Dict[str, Any]] = {}
            for hit in hits:
                source = hit.get("_source", {})
                if not source:
                    continue
                source_id = source.get("id")
                if source_id is None:
                    continue
                lookup[str(source_id)] = source

            return lookup
        except Exception as exc:
            logger.error("Error retrieving shops data: %s", exc)
            return {}

    def get_cities_lookup(self, city_ids: List[Any]) -> Dict[str, Dict[str, Any]]:
        if not self.es_client or not city_ids:
            return {}

        try:
            index_name = os.getenv("ELASTICSEARCH_CITIES_INDEX", "cities")
            normalized_ids: List[Any] = []
            seen_ids: set[Any] = set()

            for value in city_ids:
                if value is None:
                    continue

                if value not in seen_ids:
                    normalized_ids.append(value)
                    seen_ids.add(value)

                if not isinstance(value, str):
                    str_value = str(value)
                    if str_value not in seen_ids:
                        normalized_ids.append(str_value)
                        seen_ids.add(str_value)

            if not normalized_ids:
                return {}

            query_body = {
                "query": {"terms": {"id": normalized_ids}},
                "size": len(normalized_ids),
            }
            result = self.es_client.search(index=index_name, body=query_body)
            hits = result.get("hits", {}).get("hits", [])
            lookup: Dict[str, Dict[str, Any]] = {}
            for hit in hits:
                source = hit.get("_source", {})
                if not source:
                    continue
                source_id = source.get("id")
                if source_id is None:
                    continue
                lookup[str(source_id)] = source

            return lookup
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

        shop_ids: List[str] = []
        for member in members_data:
            shop_id = member.get("shop_id")
            if shop_id is None:
                continue
            shop_ids.append(str(shop_id))

        shops_lookup = self.get_shops_lookup(shop_ids)

        city_ids: List[str] = []
        for shop_info in shops_lookup.values():
            city_id = shop_info.get("city_id")
            if city_id is None:
                continue
            city_ids.append(str(city_id))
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
        cities_lookup: Dict[str, Dict[str, Any]],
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
        numeric_prices: List[int] = []
        city_price_map: Dict[str, List[int]] = {}

        for member in members:
            raw_shop_id = member.get("shop_id")
            shop_key = str(raw_shop_id) if raw_shop_id is not None else "Unknown"
            price_value = member.get("price", "N/A")
            shop_info = shops_lookup.get(shop_key, {})
            has_warranty = shop_info.get("has_warranty", False)
            city_id = shop_info.get("city_id")
            city_key = str(city_id) if city_id is not None else None
            city_info = cities_lookup.get(city_key, {}) if city_key else {}
            city_name = city_info.get("name", "Unknown")

            members_lines.append(
                f"- {shop_key}: {price_value} Toman, Warranty: {has_warranty}, City: {city_name}"
            )

            if shop_key != "Unknown":
                unique_shop_ids.add(shop_key)

            numeric_price: Optional[int] = None
            if isinstance(price_value, (int, float)):
                numeric_price = int(price_value)
            elif isinstance(price_value, str):
                try:
                    numeric_price = int(float(price_value))
                except (TypeError, ValueError):
                    numeric_price = None

            if numeric_price is not None:
                numeric_prices.append(numeric_price)
                if city_name != "Unknown":
                    city_price_map.setdefault(city_name, []).append(numeric_price)

        members_str = "\n".join(members_lines)
        unique_shop_count = len(unique_shop_ids)

        overall_stats: Dict[str, Optional[int]] = {
            "min": min(numeric_prices) if numeric_prices else None,
            "max": max(numeric_prices) if numeric_prices else None,
            "average": (
                int(round(sum(numeric_prices) / len(numeric_prices)))
                if numeric_prices
                else None
            ),
            "count": len(numeric_prices),
        }

        city_stats_list: List[Dict[str, Any]] = []
        for city_name, values in city_price_map.items():
            city_stats_list.append(
                {
                    "city": city_name,
                    "count": len(values),
                    "min": int(min(values)),
                    "max": int(max(values)),
                    "average": int(round(sum(values) / len(values))),
                }
            )

        price_stats_lines: List[str] = []
        if numeric_prices:
            price_stats_lines.append(f"- overall_min_price: {overall_stats['min']}")
            price_stats_lines.append(f"- overall_max_price: {overall_stats['max']}")
            price_stats_lines.append(
                f"- overall_average_price: {overall_stats['average']}"
            )
            price_stats_lines.append(f"- overall_price_count: {overall_stats['count']}")
        else:
            price_stats_lines.append("- No numeric price data available.")

        if city_stats_list:
            for city_entry in city_stats_list:
                price_stats_lines.append(
                    "- city_summary: {city} (count {count}, min {min}, max {max}, average {average})".format(
                        city=city_entry["city"],
                        count=city_entry["count"],
                        min=city_entry["min"],
                        max=city_entry["max"],
                        average=city_entry["average"],
                    )
                )

        price_stats_str = "\n".join(price_stats_lines)
        price_summary_payload = {
            "overall": overall_stats,
            "by_city": city_stats_list,
        }
        price_summary_json = json.dumps(price_summary_payload, ensure_ascii=False)

        template = f"""You are a Persian product assistant. Answer the user's question using ONLY the structured information supplied here.

Product Information:
- Persian name: {record.get("persian_name", "")}
- English name: {record.get("english_name", "")}
- Extra features (JSON keys may be Persian or English):
{extra_features_str}
- Sellers (price per shop):
{members_str}
- Number of unique seller stores: {unique_shop_count}
- Price statistics:
{price_stats_str}
- Price summary JSON: {price_summary_json}

Additional data you can rely on:
- Extra features may include specifications such as material, dimensions, capacity, condition, stock_status, colors, model codes and other attributes. Values can appear as strings, numbers, lists or boolean flags.
- Seller entries list prices in Toman. Use them to compute minimum, maximum or average prices when requested.
- Shop metadata (via shop_id) includes has_warranty and city_id. Use cities_lookup to turn city_id into the Persian city name.

User question: {query}

Guidelines:
1. Detect the intent (feature/specification, condition, price, seller counts, warranty, city availability, etc.).
2. For feature/specification questions, quote the exact value from extra features. If the value is a list, join items with "،". Always include important numbers or model identifiers exactly as they appear, but ensure digits are in English.
3. For condition questions, inspect keys such as "condition", "stock_status", "is_second_hand" or Persian equivalents. Interpret values like "new", "نو", 0 -> "نو" (new) and values like "used", "دست دوم", 1 -> "دست دوم" (used). Answer in natural Persian sentences (e.g., "محصول به صورت نو موجود است").
4. For price questions, rely on the numeric data supplied under "Price statistics" and "Price summary JSON":
   - Use overall statistics when the question does not specify a city.
   - When the user mentions a city, filter to the matching city entry and compute the requested metric (min/max/average) using only those sellers. If no sellers match the city, respond with "This information is not available.".
   - Return ONLY the numeric answer (English digits, no text) for min/max/average requests. Do not add currency words.
5. For seller/shop or warranty counts, return ONLY the number (English digits). Count unique shops when needed, and count warranty-enabled shops when asked.
6. For city-specific availability, count how many sellers belong to that city name.
7. Never invent data. If the relevant attribute is missing or empty, respond with exactly: "This information is not available."
8. Present answers in concise Persian text (except the pure numeric responses described above). Keep all digits in English even inside Persian sentences.
9. Before you send the final answer, scan it and replace every Persian digit (۰۱۲۳۴۵۶۷۸۹) or numbers written in persian (صفر, یک, دو, ...) with its English counterpart (0123456789) so the response never contains Persian numerals. keep the rest of the response

Examples:
Q: "از چه موادی ساخته شده است؟"
A: "از جنس چوب و فلز ساخته شده است." (if materials exist) or "This information is not available."

Q: "آیا این محصول نو است یا دست دوم؟"
A: "محصول به صورت نو موجود است." (if stock_status = new) or "This information is not available."

Q: "کمترین قیمت این کالا چقدر است؟"
A: "275000"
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
