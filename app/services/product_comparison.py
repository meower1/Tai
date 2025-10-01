from __future__ import annotations

import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Tuple

import openai
from dotenv import load_dotenv

from app.services.product_qna import get_feature_agent

_PERSIAN_DIGIT_TRANSLATION = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")

load_dotenv()

logger = logging.getLogger(__name__)


class ProductComparisonAgent:
    """Compares two products using their extra features and an LLM."""

    def __init__(self) -> None:
        self.openai_client: Optional[openai.OpenAI] = None
        self.feature_agent = get_feature_agent()
        self._setup_openai()

    def _setup_openai(self) -> None:
        api_key = os.getenv("GITHUB_TOKEN")
        base_url = os.getenv("GITHUB_MODELS_BASE_URL", "https://models.github.ai/inference")

        if not api_key:
            logger.warning("GITHUB_TOKEN not provided; product comparison disabled")
            return

        self.openai_client = openai.OpenAI(
            api_key=api_key,
            base_url=base_url,
        )
        logger.info("GitHub Models client initialized for comparison agent")

    def compare_products(
        self,
        product_ids: List[str],
        query: str,
        *,
        prefetched_records: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Optional[Dict[str, Optional[str]]]:
        if not self.openai_client:
            logger.error("OpenAI client not initialized for comparison agent")
            return None

        if len(product_ids) < 2:
            logger.error("Comparison requires at least two product IDs: %s", product_ids)
            return None

        prefetched_lookup: Dict[str, Dict[str, Any]] = {}
        if prefetched_records:
            for key, record in prefetched_records.items():
                if not isinstance(key, str) or not isinstance(record, dict):
                    continue
                prefetched_lookup[key] = record
                lowered = key.lower()
                if lowered not in prefetched_lookup:
                    prefetched_lookup[lowered] = record

        limited_product_ids = product_ids[:2]
        comparison_records: List[Optional[Dict[str, Any]]] = [None] * len(
            limited_product_ids
        )

        with ThreadPoolExecutor(max_workers=len(limited_product_ids) or 1) as executor:
            future_pairs = []
            for idx, product_id in enumerate(limited_product_ids):
                prefetched = prefetched_lookup.get(product_id) or prefetched_lookup.get(
                    product_id.lower()
                )
                future_pairs.append(
                    (
                        idx,
                        product_id,
                        executor.submit(
                            self._fetch_product_record,
                            product_id,
                            prefetched_product=prefetched,
                        ),
                    )
                )

            for idx, product_id, future in future_pairs:
                try:
                    record = future.result()
                except Exception as exc:
                    logger.error(
                        "Error fetching product record for %s: %s", product_id, exc
                    )
                    record = None
                if not record:
                    logger.warning("Product %s not found; aborting comparison", product_id)
                    return None
                comparison_records[idx] = record

        # At this point all entries should be populated
        comparison_records = [record for record in comparison_records if record]

        quick_answer = self._structured_count_comparison(query, comparison_records)
        if quick_answer:
            quick_answer["records"] = comparison_records
            return quick_answer

        prompt = self._build_prompt(comparison_records, query)

        try:
            chat_model = os.getenv("GITHUB_CHAT_MODEL_MINI", "openai/gpt-4.1-mini")
            response = self.openai_client.chat.completions.create(
                model=chat_model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
            )
            response_text = response.choices[0].message.content.strip()
            parsed: Dict[str, Any] = json.loads(response_text)

            message = parsed.get("message")
            best_product_id = parsed.get("best_product_id")

            if not isinstance(message, str):
                logger.error("Comparison agent returned invalid message: %s", message)
                return None

            if best_product_id not in {record["product_id"] for record in comparison_records}:
                logger.warning(
                    "Comparison agent returned unknown product id: %s", best_product_id
                )
                best_product_id = None

            return {
                "message": message,
                "best_product_id": best_product_id,
                "records": comparison_records,
            }
        except (json.JSONDecodeError, Exception) as exc:
            logger.error("Error in product comparison agent: %s", exc)
            return None

    def _fetch_product_record(
        self,
        product_id: str,
        *,
        prefetched_product: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        if not self.feature_agent:
            logger.error("Feature agent not initialized; cannot fetch product %s", product_id)
            return None

        if prefetched_product:
            record = prefetched_product
            if "id" not in record:
                record = {**record, "id": product_id}
        else:
            record = self.feature_agent.get_product_by_id(product_id)
        if not record:
            return None

        extra_features_raw = record.get("extra_features", "{}")
        extra_features: Dict[str, Any]

        if isinstance(extra_features_raw, str):
            try:
                extra_features = json.loads(extra_features_raw)
            except Exception:
                extra_features = {}
        elif isinstance(extra_features_raw, dict):
            extra_features = extra_features_raw
        else:
            extra_features = {}

        members_keys = record.get("members", []) or []
        members_data = (
            self.feature_agent.get_members_data(members_keys)
            if members_keys
            else []
        )

        shop_ids = [
            str(member.get("shop_id"))
            for member in members_data
            if member.get("shop_id") is not None
        ]
        shops_lookup = (
            self.feature_agent.get_shops_lookup(shop_ids) if shop_ids else {}
        )

        city_ids = [
            str(shops_lookup[shop_id].get("city_id"))
            for shop_id in shops_lookup
            if shops_lookup[shop_id].get("city_id") is not None
        ]
        cities_lookup = (
            self.feature_agent.get_cities_lookup(city_ids) if city_ids else {}
        )

        member_rows, summary = self._build_member_summary(
            members_data, shops_lookup, cities_lookup
        )

        return {
            "product_id": product_id,
            "persian_name": record.get("persian_name", ""),
            "english_name": record.get("english_name", ""),
            "extra_features": extra_features,
            "members_data": members_data,
            "shops_lookup": shops_lookup,
            "cities_lookup": cities_lookup,
            "member_rows": member_rows,
            "summary": summary,
        }

    @staticmethod
    def _normalize_price(value: Any) -> Optional[int]:
        if isinstance(value, (int, float)):
            return int(value)
        if isinstance(value, str):
            digits = value.replace(",", "").strip()
            if not digits:
                return None
            if digits.isdigit():
                return int(digits)
            try:
                return int(float(digits))
            except ValueError:
                return None
        return None

    def _build_member_summary(
        self,
        members_data: List[Dict[str, Any]],
        shops_lookup: Dict[str, Dict[str, Any]],
        cities_lookup: Dict[str, Dict[str, Any]],
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        member_rows: List[Dict[str, Any]] = []
        unique_shops: set[str] = set()
        unique_cities: set[str] = set()
        warranty_shops: set[str] = set()

        city_stats: Dict[str, Dict[str, Any]] = {}

        for member in members_data:
            raw_shop_id = member.get("shop_id")
            shop_key = str(raw_shop_id) if raw_shop_id is not None else None
            price = member.get("price")
            shop_info = shops_lookup.get(shop_key, {}) if shop_key else {}
            city_id = shop_info.get("city_id")
            city_key = str(city_id) if city_id is not None else None
            city_info = cities_lookup.get(city_key, {}) if city_key else {}
            city_name = city_info.get("name") or "Unknown"
            has_warranty = bool(shop_info.get("has_warranty", False))
            shop_score = shop_info.get("score")

            normalized_price = self._normalize_price(price)

            if shop_key:
                unique_shops.add(shop_key)
            unique_cities.add(city_name)
            if has_warranty and shop_key:
                warranty_shops.add(shop_key)

            city_entry = city_stats.setdefault(
                city_name,
                {
                    "member_count": 0,
                    "_shop_ids": set(),
                    "_warranty_shop_ids": set(),
                    "_prices": [],
                },
            )

            city_entry["member_count"] += 1
            if shop_key:
                city_entry["_shop_ids"].add(shop_key)
                if has_warranty:
                    city_entry["_warranty_shop_ids"].add(shop_key)
            if normalized_price is not None:
                city_entry["_prices"].append(normalized_price)

            member_rows.append(
                {
                    "random_key": member.get("random_key"),
                    "shop_id": shop_key,
                    "price": normalized_price if normalized_price is not None else price,
                    "has_warranty": has_warranty,
                    "shop_score": shop_score,
                    "city_name": city_name,
                }
            )

        for city_name, city_entry in city_stats.items():
            prices = city_entry.pop("_prices")
            shop_ids = city_entry.pop("_shop_ids")
            warranty_ids = city_entry.pop("_warranty_shop_ids")

            city_entry["shop_count"] = len(shop_ids)
            city_entry["warranty_shop_count"] = len(warranty_ids)

            if prices:
                avg_price = round(sum(prices) / len(prices))
                city_entry["average_price"] = avg_price
                city_entry["min_price"] = min(prices)
                city_entry["max_price"] = max(prices)
            else:
                city_entry["average_price"] = None
                city_entry["min_price"] = None
                city_entry["max_price"] = None

        known_cities = {city for city in unique_cities if city and city != "Unknown"}

        summary = {
            "unique_shop_count": len(unique_shops),
            "unique_city_count": len(known_cities),
            "warranty_shop_count": len(warranty_shops),
            "city_stats": city_stats,
        }

        return member_rows, summary

    @staticmethod
    def _normalize_query_text(text: str) -> str:
        return text.translate(_PERSIAN_DIGIT_TRANSLATION).lower()

    def _structured_count_comparison(
        self, query: str, records: List[Dict[str, Any]]
    ) -> Optional[Dict[str, Optional[str]]]:
        if len(records) < 2:
            return None

        normalized_query = self._normalize_query_text(query)

        shop_tokens = ["تعداد فروشگاه", "چند فروشگاه", "فروشگاه", "دوکاند", "دکان"]
        city_tokens = ["تعداد شهر", "چند شهر", "شهر", "شهرها"]
        warranty_tokens = ["گارانتی", "ضمانت"]

        metric_key: Optional[str] = None
        metric_label: Optional[str] = None

        def contains_any(tokens: List[str]) -> bool:
            return any(token in normalized_query for token in tokens)

        if contains_any(shop_tokens):
            metric_key = "unique_shop_count"
            metric_label = "فروشگاه"
        elif contains_any(city_tokens):
            metric_key = "unique_city_count"
            metric_label = "شهر"
        elif contains_any(warranty_tokens):
            metric_key = "warranty_shop_count"
            metric_label = "فروشگاه دارای گارانتی"

        if not metric_key or not metric_label:
            return None

        def product_name(record: Dict[str, Any]) -> str:
            return (
                record.get("persian_name")
                or record.get("english_name")
                or record.get("product_id", "محصول")
            )

        def metric_value(record: Dict[str, Any]) -> int:
            summary = record.get("summary", {}) or {}
            value = summary.get(metric_key)
            if isinstance(value, int):
                return value
            if isinstance(value, float):
                return int(round(value))
            return 0

        values = [metric_value(record) for record in records[:2]]
        names = [product_name(record) for record in records[:2]]
        product_ids = [record.get("product_id") for record in records[:2]]

        if values[0] > values[1]:
            best_product_id = product_ids[0]
            comparison_phrase = (
                f"{names[0]} با {values[0]} {metric_label} نسبت به {names[1]}"
                f" با {values[1]} {metric_label} برتری دارد."
            )
        elif values[1] > values[0]:
            best_product_id = product_ids[1]
            comparison_phrase = (
                f"{names[1]} با {values[1]} {metric_label} نسبت به {names[0]}"
                f" با {values[0]} {metric_label} برتری دارد."
            )
        else:
            best_product_id = None
            comparison_phrase = (
                f"هر دو محصول در {values[0]} {metric_label} موجود هستند."
            )

        message = (
            f"{names[0]} در {values[0]} {metric_label} و {names[1]} در {values[1]}"
            f" {metric_label} موجود است. {comparison_phrase}"
        )

        return {
            "message": message,
            "best_product_id": best_product_id,
        }

    def _build_prompt(
        self, records: List[Dict[str, Any]], query: str
    ) -> str:
        product_sections: List[str] = []

        for record in records:
            extra_features = record.get("extra_features", {})
            extra_lines = [
                f"- {key}: {value}"
                for key, value in extra_features.items()
                if value not in (None, "")
            ]
            if not extra_lines:
                extra_lines = ["- اطلاعات تکمیلی ثبت نشده است"]

            summary = record.get("summary", {}) or {}
            city_stats = summary.get("city_stats", {}) if isinstance(summary, dict) else {}
            city_lines: List[str] = []
            for city_name, city_info in city_stats.items():
                avg_price = city_info.get("average_price")
                avg_text = str(avg_price) if avg_price is not None else "N/A"
                min_price = city_info.get("min_price")
                max_price = city_info.get("max_price")
                min_text = str(min_price) if min_price is not None else "N/A"
                max_text = str(max_price) if max_price is not None else "N/A"
                city_lines.append(
                    "- {city}: shops {shops}, members {members}, warranty_shops {warranty}, avg_price {avg_price}, min_price {min_price}, max_price {max_price}".format(
                        city=city_name,
                        shops=city_info.get("shop_count", 0),
                        members=city_info.get("member_count", 0),
                        warranty=city_info.get("warranty_shop_count", 0),
                        avg_price=avg_text,
                        min_price=min_text,
                        max_price=max_text,
                    )
                )
            if not city_lines:
                city_lines = ["- هیچ اطلاعات شهری ثبت نشده است"]

            member_rows = record.get("member_rows", [])
            member_lines: List[str] = []
            for member in member_rows[:20]:
                member_lines.append(
                    "- shop {shop} (city {city}, warranty {warranty}, score {score}): price {price}".format(
                        shop=member.get("shop_id", "Unknown"),
                        city=member.get("city_name", "Unknown"),
                        warranty="yes" if member.get("has_warranty") else "no",
                        score=member.get("shop_score", "N/A"),
                        price=member.get("price", "N/A"),
                    )
                )
            if len(member_rows) > 20:
                member_lines.append(
                    f"- ... و {len(member_rows) - 20} مورد دیگر"
                )
            if not member_lines:
                member_lines = ["- هیچ عرضه‌کننده‌ای ثبت نشده است"]

            product_sections.append(
                """Product ID: {product_id}
Persian name: {persian_name}
English name: {english_name}
Unique shops: {unique_shops}
Unique cities: {unique_cities}
Warranty shops: {warranty_shops}

Extra features:
{extra_section}

Seller entries:
{members_section}

City availability summary:
{city_section}
""".format(
                    product_id=record.get("product_id", ""),
                    persian_name=record.get("persian_name", ""),
                    english_name=record.get("english_name", ""),
                    unique_shops=summary.get("unique_shop_count", 0),
                    unique_cities=summary.get("unique_city_count", 0),
                    warranty_shops=summary.get("warranty_shop_count", 0),
                    extra_section="\n".join(extra_lines),
                    members_section="\n".join(member_lines),
                    city_section="\n".join(city_lines),
                )
            )

        products_block = "\n\n".join(product_sections)

        return f"""You are a Persian assistant that compares two products using the structured data provided.
Use only these facts. Justify your conclusion with explicit numbers (shop counts, city coverage, prices, warranties).

Data:
{products_block}

User question:
{query}

Instructions:
1. Focus on the user's criteria (shop availability, city coverage, price in specific cities, warranties, feature differences).
2. When prices are involved, cite the exact numbers (English digits). For city-specific comparisons, rely on the city summary or the listed seller entries filtered to that city.
3. If the data is insufficient to pick a winner, set best_product_id to null and explain why.
4. Answer in concise Persian, referencing the decisive facts. Do not invent data. Keep digits in English.
5. Output strict JSON: {{"message": "...", "best_product_id": "..." or null}}.
"""


_comparison_agent: Optional[ProductComparisonAgent] = None


def get_comparison_agent() -> ProductComparisonAgent:
    global _comparison_agent
    if _comparison_agent is None:
        _comparison_agent = ProductComparisonAgent()
    return _comparison_agent


def compare_products(
    product_ids: List[str],
    query: str,
    *,
    prefetched_records: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Optional[Dict[str, Optional[str]]]:
    agent = get_comparison_agent()
    return agent.compare_products(
        product_ids,
        query,
        prefetched_records=prefetched_records,
    )
