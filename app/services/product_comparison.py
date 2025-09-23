from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional

import openai
from dotenv import load_dotenv

from app.services.product_qna import get_feature_agent

load_dotenv()

logger = logging.getLogger(__name__)


class ProductComparisonAgent:
    """Compares two products using their extra features and an LLM."""

    def __init__(self) -> None:
        self.openai_client: Optional[openai.OpenAI] = None
        self.feature_agent = get_feature_agent()
        self._setup_openai()

    def _setup_openai(self) -> None:
        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL")

        if not api_key:
            logger.warning("OPENAI_API_KEY not provided; product comparison disabled")
            return

        self.openai_client = openai.OpenAI(
            api_key=api_key,
            base_url=base_url if base_url else None,
        )
        logger.info("OpenAI client initialized for comparison agent")

    def compare_products(
        self, product_ids: List[str], query: str
    ) -> Optional[Dict[str, Optional[str]]]:
        if not self.openai_client:
            logger.error("OpenAI client not initialized for comparison agent")
            return None

        if len(product_ids) < 2:
            logger.error("Comparison requires at least two product IDs: %s", product_ids)
            return None

        comparison_records: List[Dict[str, Any]] = []

        for product_id in product_ids[:2]:
            record = self._fetch_product_record(product_id)
            if not record:
                logger.warning("Product %s not found; aborting comparison", product_id)
                return None
            comparison_records.append(record)

        prompt = self._build_prompt(comparison_records, query)

        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4.1-mini",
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
            }
        except (json.JSONDecodeError, Exception) as exc:
            logger.error("Error in product comparison agent: %s", exc)
            return None

    def _fetch_product_record(self, product_id: str) -> Optional[Dict[str, Any]]:
        if not self.feature_agent:
            logger.error("Feature agent not initialized; cannot fetch product %s", product_id)
            return None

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

        return {
            "product_id": product_id,
            "persian_name": record.get("persian_name", ""),
            "english_name": record.get("english_name", ""),
            "extra_features": extra_features,
        }

    def _build_prompt(
        self, records: List[Dict[str, Any]], query: str
    ) -> str:
        products_json = json.dumps(records, ensure_ascii=False, indent=2)

        return f"""You are a Persian assistant that compares exactly two products based on the provided structured data.
Each product includes its id, names, and extra_features dictionary. Extra feature values can be strings, numbers, lists or booleans.
Use only the supplied data. Never invent attributes.

Products:
{products_json}

User question:
{query}

Instructions:
1. Focus on the aspects the user mentions (material, availability, price, etc.).
2. Quote definitive facts from extra_features when explaining. If a value is a list, join entries with "،".
3. Always pick exactly one product_id from the provided list as best_product_id when enough information exists. If the data is insufficient for a justified choice, set best_product_id to null and explain the limitation.
4. Answer in fluent Persian with English digits where needed. Provide a concise reason that directly references the relevant feature values.
5. Return output strictly as compact JSON with keys "message" (string) and "best_product_id" (string or null). Do not add extra text.
"""


_comparison_agent: Optional[ProductComparisonAgent] = None


def get_comparison_agent() -> ProductComparisonAgent:
    global _comparison_agent
    if _comparison_agent is None:
        _comparison_agent = ProductComparisonAgent()
    return _comparison_agent


def compare_products(product_ids: List[str], query: str) -> Optional[Dict[str, Optional[str]]]:
    agent = get_comparison_agent()
    return agent.compare_products(product_ids, query)
