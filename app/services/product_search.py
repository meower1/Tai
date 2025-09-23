from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from elasticsearch import Elasticsearch
import openai

from app.services.product_qna import get_feature_agent
from app.services.product_comparison import get_comparison_agent

load_dotenv()

logger = logging.getLogger(__name__)


class SearchAgent:
    """AI-powered search agent that orchestrates product retrieval scenarios."""

    def __init__(self) -> None:
        self.es_client: Optional[Elasticsearch] = None
        self.openai_client: Optional[openai.OpenAI] = None
        self.feature_agent = get_feature_agent()
        self.comparison_agent = get_comparison_agent()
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
            logger.info("Elasticsearch client initialized for search agent")
        elif es_host:
            self.es_client = Elasticsearch(es_host)
            logger.info(
                "Elasticsearch client initialized without auth for search agent"
            )
        else:
            logger.warning("Elasticsearch URL not configured; product search disabled")

        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL")

        if api_key:
            self.openai_client = openai.OpenAI(
                api_key=api_key,
                base_url=base_url if base_url else None,
            )
            logger.info("OpenAI client initialized for search agent")
        else:
            logger.warning("OPENAI_API_KEY not provided; search analysis disabled")

    def is_ready(self) -> bool:
        return self.es_client is not None and self.openai_client is not None

    @staticmethod
    def _convert_persian_digits(text: str) -> str:
        return text.translate(str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789"))

    def process_query(self, raw_query: str, top_k: int = 3) -> Dict[str, Any]:
        debug_mode = os.getenv("DEBUG", "false").lower() in ("true", "1", "yes", "on")

        if debug_mode:
            logger.info("=== QUERY PROCESSING START ===")
            logger.info("Raw query: %s", raw_query)
            logger.info("Top-k requested: %d", top_k)

        logger.info("Processing query: %s", raw_query)

        query_analysis = self._analyze_query(raw_query)
        cleaned_query = query_analysis["cleaned_query"]

        if query_analysis.get("compares_products"):
            comparison_result = self._handle_product_comparison(raw_query, query_analysis)
            if comparison_result:
                if debug_mode:
                    logger.info(
                        "Comparison flow result: %s",
                        json.dumps(comparison_result, indent=2, ensure_ascii=False),
                    )
                return comparison_result

            if debug_mode:
                logger.info(
                    "Comparison flow fallback activated; continuing with standard search"
                )

            query_analysis["compares_products"] = False
            query_analysis["compared_products"] = []

        if debug_mode:
            logger.info(
                "Query analysis result: %s",
                json.dumps(query_analysis, indent=2, ensure_ascii=False),
            )

        embedding = self._generate_embedding(cleaned_query)

        if not embedding:
            if debug_mode:
                logger.warning("No embedding generated, returning empty result")
            return self._empty_result(query_analysis)

        if debug_mode:
            logger.info("Generated embedding with %d dimensions", len(embedding))

        products = self._search_products(
            embedding,
            cleaned_query,
            query_analysis["contains_product_code"],
            top_k=top_k,
        )
        top_product_id: Optional[str] = None
        for product in products:
            product_id = product.get("product_id")
            if product_id:
                top_product_id = product_id
                break

        base_keys = [top_product_id] if top_product_id else []

        result = {
            "asked_extra_features": query_analysis["asked_extra_features"],
            "contains_product_code": query_analysis["contains_product_code"],
            "cleaned_query": cleaned_query,
            "top_product_id": top_product_id,
            "products": products,
            "message": None,
            "base_random_keys": base_keys,
            "member_random_keys": [],
            "compares_products": query_analysis.get("compares_products", False),
            "compared_products": query_analysis.get("compared_products", []),
            "comparison_debug": None,
        }

        if debug_mode:
            logger.info(
                "Initial result before processing: %s",
                json.dumps(result, indent=2, ensure_ascii=False),
            )

        if query_analysis["contains_product_code"] and products:
            if debug_mode:
                logger.info("Product code detected, applying refinement...")

            result = self._refine_product_code_results(result)
            top_id = result.get("top_product_id")
            if top_id:
                result["base_random_keys"] = [top_id]
            else:
                result["base_random_keys"] = []

            if query_analysis["asked_extra_features"] and result["top_product_id"]:
                if debug_mode:
                    logger.info(
                        "Extra features question detected after refinement, getting feature answer..."
                    )

                feature_answer = self._answer_feature_question(
                    result["top_product_id"], raw_query
                )
                if feature_answer:
                    if debug_mode:
                        logger.info("Feature answer received: %s", feature_answer)
                    result["message"] = feature_answer
                    result["base_random_keys"] = []
                    result["member_random_keys"] = []
        elif query_analysis["asked_extra_features"] and result["top_product_id"]:
            if debug_mode:
                logger.info(
                    "Extra features question detected without product code, getting feature answer..."
                )

            feature_answer = self._answer_feature_question(
                result["top_product_id"], raw_query
            )
            if feature_answer:
                if debug_mode:
                    logger.info("Feature answer received: %s", feature_answer)
                result["message"] = feature_answer
                result["base_random_keys"] = []
                result["member_random_keys"] = []

        if debug_mode:
            logger.info(
                "Final processing result: %s",
                json.dumps(result, indent=2, ensure_ascii=False),
            )
            logger.info("=== QUERY PROCESSING END ===")

        return result

    def _empty_result(self, query_analysis: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "asked_extra_features": query_analysis.get("asked_extra_features", False),
            "contains_product_code": query_analysis.get("contains_product_code", False),
            "cleaned_query": query_analysis.get("cleaned_query", ""),
            "top_product_id": None,
            "products": [],
            "message": None,
            "base_random_keys": [],
            "member_random_keys": [],
            "compares_products": query_analysis.get("compares_products", False),
            "compared_products": query_analysis.get("compared_products", []),
            "comparison_debug": None,
        }

    def _answer_feature_question(self, product_id: str, query: str) -> Optional[str]:
        if not self.feature_agent:
            return None
        try:
            return self.feature_agent.answer_product_question(product_id, query)
        except Exception as exc:  # Defensive guard; feature agent logs details
            logger.error("Error answering feature question: %s", exc)
            return None

    def _extract_product_extra_features(self, product_id: str) -> Dict[str, Any]:
        if not self.feature_agent:
            return {}

        try:
            record = self.feature_agent.get_product_by_id(product_id)
        except Exception as exc:
            logger.error(
                "Error retrieving product %s for comparison debug: %s", product_id, exc
            )
            return {}

        if not record:
            return {}

        extra_features = record.get("extra_features", {})

        if isinstance(extra_features, str):
            try:
                extra_features = json.loads(extra_features)
            except Exception:
                extra_features = {}

        if not isinstance(extra_features, dict):
            return {}

        return extra_features

    def _handle_product_comparison(
        self, raw_query: str, query_analysis: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        candidates: List[Dict[str, Any]] = []
        for item in query_analysis.get("compared_products", []):
            if isinstance(item, dict) and item.get("product_id"):
                candidates.append(item)

        if len(candidates) < 2:
            logger.warning(
                "Comparison detected but unable to resolve two products: %s",
                query_analysis.get("compared_products"),
            )
            return None

        candidates = candidates[:2]

        if not self.comparison_agent:
            logger.error("Comparison agent unavailable")
            return None

        product_ids = [candidate["product_id"] for candidate in candidates]
        comparison_response = self.comparison_agent.compare_products(
            product_ids, raw_query
        )

        if not comparison_response or not isinstance(
            comparison_response.get("message"), str
        ):
            logger.error("Comparison agent returned invalid response: %s", comparison_response)
            return None

        best_id = comparison_response.get("best_product_id")
        if best_id not in product_ids:
            logger.warning(
                "Comparison agent best id not among candidates: %s", best_id
            )
            best_id = None

        products_list = self._collect_comparison_products(candidates)

        comparison_details: List[Dict[str, Any]] = []
        for candidate, product_id in zip(candidates, product_ids):
            comparison_details.append(
                {
                    "input_cleaned_query": candidate.get("cleaned_query"),
                    "top_product_id": product_id,
                    "search_results": (candidate.get("products", []) or [])[:3],
                    "extra_features": self._extract_product_extra_features(product_id),
                }
            )

        comparison_debug = {
            "products": comparison_details,
            "best_product_id": best_id,
        }

        return {
            "asked_extra_features": False,
            "contains_product_code": query_analysis.get("contains_product_code", False),
            "cleaned_query": query_analysis.get("cleaned_query", ""),
            "top_product_id": best_id,
            "products": products_list,
            "message": comparison_response.get("message"),
            "base_random_keys": [best_id] if best_id else [],
            "member_random_keys": [],
            "compares_products": True,
            "compared_products": product_ids,
            "comparison_debug": comparison_debug,
        }

    def _collect_comparison_products(
        self, candidates: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        merged: List[Dict[str, Any]] = []
        seen_ids: set[str] = set()

        for candidate in candidates:
            for product in candidate.get("products", []):
                product_id = product.get("product_id")
                if not product_id or product_id in seen_ids:
                    continue
                merged.append(product)
                seen_ids.add(product_id)

        for candidate in candidates:
            product_id = candidate.get("product_id")
            if product_id and product_id not in seen_ids:
                merged.append(  # minimal fallback when no search details present
                    {
                        "product_id": product_id,
                        "product_title": candidate.get("product_title"),
                    }
                )
                seen_ids.add(product_id)

        return merged

    def _resolve_product_for_comparison(
        self, cleaned_query: str, contains_product_code: bool
    ) -> Optional[Dict[str, Any]]:
        embedding = self._generate_embedding(cleaned_query)
        if not embedding:
            return None

        products = self._search_products(
            embedding,
            cleaned_query,
            contains_product_code,
            top_k=3,
        )

        if not products:
            return None

        interim_result = {
            "asked_extra_features": False,
            "contains_product_code": contains_product_code,
            "cleaned_query": cleaned_query,
            "top_product_id": products[0].get("product_id"),
            "products": products,
            "message": None,
            "base_random_keys": [],
            "member_random_keys": [],
            "compares_products": False,
            "compared_products": [],
        }

        if contains_product_code:
            interim_result = self._refine_product_code_results(interim_result)

        top_product_id = interim_result.get("top_product_id")
        if not top_product_id:
            return None

        selected = next(
            (
                item
                for item in interim_result.get("products", [])
                if item.get("product_id") == top_product_id
            ),
            None,
        )

        product_title = None
        if selected and isinstance(selected.get("product_title"), str):
            product_title = selected.get("product_title")
        elif interim_result.get("products"):
            product_title = interim_result["products"][0].get("product_title")

        return {
            "product_id": top_product_id,
            "product_title": product_title,
            "products": interim_result.get("products", []),
            "cleaned_query": cleaned_query,
            "contains_product_code": contains_product_code,
        }

    def _refine_product_code_results(
        self, initial_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        if not self.openai_client:
            return initial_result

        debug_mode = os.getenv("DEBUG", "false").lower() in ("true", "1", "yes", "on")

        if debug_mode:
            logger.info("=== REFINEMENT PROCESS START ===")
            logger.info(
                "Initial result before refinement: %s",
                json.dumps(initial_result, indent=2, ensure_ascii=False),
            )

        prompt = self._build_refinement_prompt(
            initial_result["cleaned_query"], initial_result["products"]
        )

        if debug_mode:
            logger.info("Refinement prompt sent to OpenAI: %s", prompt)

        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4.1-nano",
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
            )
            response_text = response.choices[0].message.content.strip()

            if debug_mode:
                logger.info("Raw OpenAI refinement response: %s", response_text)

            refined_result = json.loads(response_text)

            if debug_mode:
                logger.info(
                    "Parsed refinement result: %s",
                    json.dumps(refined_result, indent=2, ensure_ascii=False),
                )

            refined_products = refined_result.get(
                "products", initial_result["products"]
            )
            normalized_products: List[Dict[str, Any]] = []
            seen_ids: set[str] = set()

            def title_for(product_id: str) -> Optional[str]:
                for item in initial_result["products"]:
                    if item.get("product_id") == product_id:
                        return item.get("product_title")
                return None

            if debug_mode:
                logger.info(
                    "Processing refined products list: %s",
                    json.dumps(refined_products, indent=2, ensure_ascii=False),
                )

            if isinstance(refined_products, list):
                for i, item in enumerate(refined_products):
                    if not isinstance(item, dict):
                        if debug_mode:
                            logger.warning(
                                "Skipping non-dict item at index %d: %s", i, item
                            )
                        continue
                    product_id = item.get("product_id")
                    if not product_id or product_id in seen_ids:
                        if debug_mode:
                            logger.warning(
                                "Skipping duplicate/empty product_id at index %d: %s",
                                i,
                                product_id,
                            )
                        continue
                    product_title = item.get("product_title") or title_for(product_id)
                    processed_product = {
                        "product_id": product_id,
                        "product_title": product_title,
                    }

                    if debug_mode:
                        logger.info(
                            "Added refined product %d: %s",
                            i + 1,
                            json.dumps(processed_product, ensure_ascii=False),
                        )

                    normalized_products.append(processed_product)
                    seen_ids.add(product_id)

            # Add any missing products from initial results
            initial_products_added = 0
            for item in initial_result["products"]:
                product_id = item.get("product_id")
                if product_id and product_id not in seen_ids:
                    normalized_products.append(item)
                    seen_ids.add(product_id)
                    initial_products_added += 1
                    if debug_mode:
                        logger.info(
                            "Added missing initial product: %s",
                            json.dumps(item, ensure_ascii=False),
                        )

            if debug_mode:
                logger.info(
                    "Added %d products from initial results that were missing from refinement",
                    initial_products_added,
                )

            if not normalized_products:
                if debug_mode:
                    logger.warning(
                        "No normalized products found, falling back to initial products"
                    )
                normalized_products = initial_result["products"]

            refined_top = refined_result.get("top_product_id")
            initial_top = initial_result.get("top_product_id")
            final_top = refined_top or initial_top

            if debug_mode:
                logger.info("Top product ID selection:")
                logger.info("  - Refined top: %s", refined_top)
                logger.info("  - Initial top: %s", initial_top)
                logger.info("  - Final top: %s", final_top)

            result = {
                **initial_result,
                "top_product_id": final_top,
                "products": normalized_products,
            }
            top_id = result.get("top_product_id")
            result["base_random_keys"] = [top_id] if top_id else []

            if debug_mode:
                logger.info(
                    "Final refined result: %s",
                    json.dumps(result, indent=2, ensure_ascii=False),
                )
                logger.info("=== REFINEMENT PROCESS END ===")

            return result

        except (json.JSONDecodeError, Exception) as exc:
            if debug_mode:
                logger.error("Error in refinement process: %s", exc)
                logger.info("Falling back to initial result due to refinement error")
            logger.error("Error refining product code results: %s", exc)
            return initial_result

    def _analyze_query(self, raw_query: str) -> Dict[str, Any]:
        if not self.openai_client:
            return {
                "cleaned_query": self._convert_persian_digits(raw_query.strip()),
                "contains_product_code": False,
                "asked_extra_features": False,
                "compares_products": False,
                "compared_products": [],
            }

        prompt = self._build_analysis_prompt(raw_query)

        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4.1-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
            )
            response_text = response.choices[0].message.content.strip()
            result = json.loads(response_text)
            cleaned = self._convert_persian_digits(result.get("cleaned_query", ""))

            compares_products = bool(result.get("compares_products", False))
            comparison_targets: List[Dict[str, Any]] = []

            raw_compared = result.get("compared_products", [])
            if isinstance(raw_compared, list):
                for item in raw_compared:
                    cleaned_item = ""
                    contains_code = False

                    if isinstance(item, dict):
                        cleaned_item = item.get("cleaned_query", "")
                        contains_code = bool(item.get("contains_product_code", False))
                    elif isinstance(item, str):
                        cleaned_item = item
                    else:
                        continue

                    cleaned_item = self._convert_persian_digits(cleaned_item.strip())
                    if cleaned_item:
                        comparison_targets.append(
                            {
                                "cleaned_query": cleaned_item,
                                "contains_product_code": contains_code,
                            }
                        )

            comparison_results: List[Dict[str, Any]] = []
            if compares_products:
                for target in comparison_targets[:2]:
                    resolved = self._resolve_product_for_comparison(
                        target["cleaned_query"], target["contains_product_code"]
                    )
                    if resolved:
                        comparison_results.append(resolved)

            if len(comparison_results) < 2:
                compares_products = False
                comparison_results = []

            asked_extra_features = bool(result.get("asked_extra_features", False))
            if compares_products:
                asked_extra_features = False

            return {
                "cleaned_query": cleaned,
                "contains_product_code": bool(
                    result.get("contains_product_code", False)
                ),
                "asked_extra_features": asked_extra_features,
                "compares_products": compares_products,
                "compared_products": comparison_results,
            }
        except (json.JSONDecodeError, Exception) as exc:
            logger.error("Error analyzing query: %s", exc)
            return {
                "cleaned_query": self._convert_persian_digits(raw_query.strip()),
                "contains_product_code": False,
                "asked_extra_features": False,
                "compares_products": False,
                "compared_products": [],
            }

    @staticmethod
    def _build_analysis_prompt(raw_query: str) -> str:
        prompt = """
Task:
Clean and analyze Persian product queries by removing unnecessary words while preserving product-specific information.
Convert any Persian digits (۰۱۲۳۴۵۶۷۸۹) to English digits (0123456789).

Cleaning Rules:
Remove these common greeting/filler words ONLY: سلام, داداش, داداشم, لطفا, لطفاً, میخوام, می‌خوام, میخواهم, می‌خواهم, ممنون, ممنونم, تشکر, متشکرم, خواهشمندم

IMPORTANT: Keep ALL product-related information including:
- Product codes/models (e.g., کد 225, مدل 122, A52, GE9845)
- Brand names
- Specifications (سایز, رنگ, ظرفیت, etc.)
- Materials (فلزی, سرامیکی, پلاستیکی, etc.)
- Descriptive attributes
- Shipping/payment terms (پس کرایه, پس‌کرایه, ارسال رایگان, تحویل فوری)
- Conditional/polite phrases when part of product description (اگر موجود دارید, در صورت امکان)

Product Code Detection (contains_product_code = true):
Set to true if query contains ANY of these patterns:
- "کد" followed by numbers/letters (کد 225, کد GE9845)
- "مدل" followed by numbers/letters (مدل 122, مدل A52)
- Alphanumeric product codes (A52, GE9845, J131)
- Product-specific identifiers that look like codes

Feature Question Detection (asked_extra_features = true):
Set to true ONLY for explicit questions that use interrogative words or question marks:
- Questions about price: "قیمت چقدر است؟", "چند تومان؟", "کمترین قیمت", "متوسط قیمت"
- Questions about features: "از چه موادی ساخته شده؟", "چه رنگی است؟", "ابعاد چقدر است؟"
- Questions about availability: "چند فروشگاه دارد؟", "در کدام شهر موجود است؟"
- Questions about specifications: "تراکم ... چقدر است؟", "متراژ ... چقدر است؟", "وضعیت محصول ... چگونه است؟"
- Questions about city/cities or location-based queries: Remove any city or location references including:
  * "در شهر [city name]" (e.g., "در شهر قم", "در شهر تهران", "در شیراز")
  * "[city name] در" or "در [city name]" 
  * Direct city mentions like "تهران", "قم", "اصفهان", "مشهد", "شیراز", "کرج", etc.
  * Location phrases like "در کدام شهر", "در چه شهری", "کجا موجود است"
  * Regional references like "در استان [province]", "منطقه [region]"
  * Store location queries like "فروشگاه در [city]", "نمایندگی در [location]"
  
  Example transformations:
  - "خردکن سیلور کرست مدل NF-1923 تیغه تیتانیومی در شهر قم" → "خردکن سیلور کرست مدل NF-1923 تیغه تیتانیومی"
  - "قیمت لپ تاپ ایسوس در تهران" → "قیمت لپ تاپ ایسوس"
  - "کجا می‌توانم گوشی سامسونگ در اصفهان پیدا کنم" → "گوشی سامسونگ"

Set to false when:
- User only states preferences without questions
- Includes conditional phrases like "اگر موجود دارید" (not a question about current availability)
- Mentions attributes as part of product description

Product Comparison Detection (compares_products = true):
- Detect when the user explicitly compares exactly two distinct products/bases.
- Preserve every identifier for each product (names, model codes, attributes) in its own cleaned_query entry.
- For comparisons, populate compared_products with TWO objects of the form:
  {"cleaned_query": "...", "contains_product_code": true/false}
- When compares_products is true, force asked_extra_features to false to avoid running both flows.
- If you cannot confidently extract two products, set compares_products to false and return an empty compared_products list.

Output Format:
{
    "cleaned_query": "cleaned Persian product name",
    "contains_product_code": true/false,
    "asked_extra_features": true/false,
    "compares_products": true/false,
    "compared_products": [
        {"cleaned_query": "product A", "contains_product_code": true/false},
        {"cleaned_query": "product B", "contains_product_code": true/false}
    ]
}

Examples:

Input: سلام، من به دنبال خرید ساعت دیواری مدرن فلزی سایز 60 مدل 122 هستم. (پس کرایه) اگر موجود دارید لطفا راهنمایی کنید. ممنون.
Output: {"cleaned_query": "ساعت دیواری مدرن فلزی سایز 60 مدل 122 پس کرایه", "contains_product_code": true, "asked_extra_features": false}

Input: تراکم قالی فرش 1200 شانه برجسته نقشه برکه زمینه یاسی - 12 متری چقدر است؟
Output: {"cleaned_query": "قالی فرش 1200 شانه برجسته نقشه برکه زمینه یاسی 12 متری", "contains_product_code": false, "asked_extra_features": true}

Input: آبمیوه گیری جنرال مدل GE9845 چند کاره: این پایه چند فروشگاه با ضمانت دارد؟
Output: {"cleaned_query": "آبمیوه گیری جنرال مدل GE9845 چند کاره", "contains_product_code": true, "asked_extra_features": true}

Input: آیا می‌توانید به من بگویید که وضعیت محصول "رولت خوری دست ساز سرامیکی رودخانه" از نظر نو یا دست دوم بودن چگونه است؟
Output: {"cleaned_query": "رولت خوری دست ساز سرامیکی رودخانه", "contains_product_code": false, "asked_extra_features": true}

Input: می‌خواستم بپرسم اندازه و متراژ فرش طلایی جدید الماس سیلور 1200 شانه چقدر است؟
Output: {"cleaned_query": "فرش طلایی جدید الماس سیلور 1200 شانه", "contains_product_code": false, "asked_extra_features": true}

Input: کدام یک از این ماگ‌های خرید "ماگ-لیوان هندوانه فانتزی و کارتونی کد 1375" یا "ماگ لته خوری سرامیکی با زیره کد 741" برای نوجوان مناسب‌تر است؟
Output: {
  "cleaned_query": "ماگ لیوان هندوانه فانتزی کارتونی کد 1375 و ماگ لته خوری سرامیکی با زیره کد 741",
  "contains_product_code": true,
  "asked_extra_features": false,
  "compares_products": true,
  "compared_products": [
    {"cleaned_query": "ماگ لیوان هندوانه فانتزی کارتونی کد 1375", "contains_product_code": true},
    {"cleaned_query": "ماگ لته خوری سرامیکی با زیره کد 741", "contains_product_code": true}
  ]
}

Input: {raw_query}
Output:"""
        return prompt.replace("{raw_query}", raw_query)

    def _generate_embedding(self, text: str) -> List[float]:
        if not self.openai_client or not text.strip():
            return []

        debug_mode = os.getenv("DEBUG", "false").lower() in ("true", "1", "yes", "on")

        if debug_mode:
            logger.info("Generating embedding for text: '%s'", text)

        try:
            response = self.openai_client.embeddings.create(
                model="text-embedding-3-small",
                input=text.strip(),
            )
            embedding = response.data[0].embedding

            if debug_mode:
                logger.info(
                    "Successfully generated embedding with %d dimensions",
                    len(embedding),
                )
                logger.info("Embedding sample (first 10 values): %s", embedding[:10])

            return embedding
        except Exception as exc:
            if debug_mode:
                logger.error("Failed to generate embedding: %s", exc)
            logger.error("Error generating embedding: %s", exc)
            return []

    def _search_products(
        self,
        embedding: List[float],
        cleaned_query: str,
        contains_product_code: bool,
        top_k: int = 3,
    ) -> List[Dict[str, Any]]:
        if not embedding:
            return []

        if contains_product_code:
            return self._hybrid_search(embedding, cleaned_query, top_k)

        return self._vector_search(embedding, top_k=top_k)

    def _hybrid_search(
        self,
        embedding: List[float],
        cleaned_query: str,
        top_k: int,
    ) -> List[Dict[str, Any]]:
        if not self.es_client:
            return []

        debug_mode = os.getenv("DEBUG", "false").lower() in ("true", "1", "yes", "on")
        fetch_size = max(top_k, min(top_k * 2, 20))
        code_tokens = self._extract_product_code_tokens(cleaned_query)
        keyword_tokens = self._extract_query_keywords(cleaned_query, code_tokens)

        if debug_mode:
            logger.info("Hybrid search enabled (product code detected)")
            logger.info("Hybrid search code tokens: %s", code_tokens)
            logger.info("Hybrid search keyword tokens: %s", keyword_tokens)

        vector_products = self._vector_search(embedding, top_k=fetch_size)
        lexical_products = self._lexical_search(
            cleaned_query,
            fetch_size,
            code_tokens,
        )

        combined: List[Dict[str, Any]] = []
        seen_ids: set[str] = set()

        def add_products(products: List[Dict[str, Any]], base_score: float) -> None:
            for idx, product in enumerate(products):
                product_id = product.get("product_id")
                if not product_id or product_id in seen_ids:
                    continue

                combined_product = dict(product)
                match_score = self._score_product_match(
                    combined_product.get("product_title", ""),
                    code_tokens,
                    keyword_tokens,
                )
                hybrid_score = base_score - idx + match_score
                combined_product["_hybrid_score"] = hybrid_score

                if debug_mode:
                    combined_product["_debug_hybrid_base"] = base_score
                    combined_product["_debug_match_score"] = match_score
                    combined_product["_debug_hybrid_score"] = hybrid_score
                else:
                    combined_product.pop("_debug_score", None)
                    combined_product.pop("_debug_rank", None)
                    combined_product.pop("_debug_source", None)
                    combined_product.pop("_debug_full_source", None)

                combined.append(combined_product)
                seen_ids.add(product_id)

        add_products(lexical_products, 200.0)
        add_products(vector_products, 100.0)

        combined.sort(key=lambda item: item.get("_hybrid_score", 0), reverse=True)
        final_results = combined[:top_k]

        if debug_mode:
            logger.info(
                "Hybrid search combined results: %s",
                json.dumps(final_results, indent=2, ensure_ascii=False),
            )

        for item in final_results:
            item.pop("_hybrid_score", None)
            if not debug_mode:
                item.pop("_debug_hybrid_base", None)
                item.pop("_debug_match_score", None)
                item.pop("_debug_hybrid_score", None)

        return final_results

    def _lexical_search(
        self,
        cleaned_query: str,
        top_k: int,
        code_tokens: List[str],
    ) -> List[Dict[str, Any]]:
        if not self.es_client:
            return []

        debug_mode = os.getenv("DEBUG", "false").lower() in ("true", "1", "yes", "on")
        should_clauses: List[Dict[str, Any]] = []
        stripped_query = cleaned_query.strip()
        normalized_query = self._convert_persian_digits(stripped_query)

        if stripped_query:
            should_clauses.append(
                {
                    "match_phrase": {
                        "persian_name": {
                            "query": stripped_query,
                            "boost": 8.0,
                        }
                    }
                }
            )
            should_clauses.append(
                {
                    "match": {
                        "persian_name": {
                            "query": stripped_query,
                            "operator": "or",
                            "minimum_should_match": "70%",
                            "boost": 6.0,
                        }
                    }
                }
            )
            should_clauses.append(
                {
                    "multi_match": {
                        "query": stripped_query,
                        "fields": ["persian_name^2", "english_name"],
                        "type": "most_fields",
                        "minimum_should_match": "70%",
                        "boost": 5.0,
                    }
                }
            )

        if normalized_query and normalized_query != stripped_query:
            should_clauses.append(
                {
                    "match_phrase": {
                        "persian_name": {
                            "query": normalized_query,
                            "boost": 7.5,
                        }
                    }
                }
            )

        for token in code_tokens:
            should_clauses.append(
                {
                    "match_phrase": {
                        "persian_name": {
                            "query": token,
                            "boost": 12.0,
                        }
                    }
                }
            )
            should_clauses.append(
                {
                    "match": {
                        "persian_name": {
                            "query": token,
                            "boost": 9.0,
                        }
                    }
                }
            )

        if not should_clauses:
            return []

        query_body = {
            "query": {
                "bool": {
                    "should": should_clauses,
                    "minimum_should_match": 1,
                }
            },
            "_source": {"excludes": ["embedding"]},
            "size": top_k,
        }

        if debug_mode:
            logger.info(
                "Lexical search query body: %s",
                json.dumps(query_body, indent=2, ensure_ascii=False),
            )

        try:
            index_name = os.getenv("ELASTICSEARCH_INDEX", "products_embeddings")
            result = self.es_client.search(index=index_name, body=query_body)
            hits = result.get("hits", {}).get("hits", [])

            if debug_mode:
                logger.info("Lexical search returned %d hits", len(hits))
                logger.info(
                    "Raw lexical search hits: %s",
                    json.dumps(hits, indent=2, ensure_ascii=False),
                )

            products: List[Dict[str, Any]] = []
            for i, hit in enumerate(hits):
                product_data = self._format_product_hit(
                    hit,
                    i + 1,
                    debug_mode,
                    "lexical",
                )
                if not product_data:
                    continue

                if debug_mode:
                    logger.info(
                        "Lexical product %d: ID=%s, Score=%.4f, Title=%s",
                        i + 1,
                        product_data["product_id"],
                        product_data.get("_debug_score", 0.0),
                        product_data["product_title"],
                    )

                products.append(product_data)

            if debug_mode:
                logger.info(
                    "Final lexical search products: %s",
                    json.dumps(products, indent=2, ensure_ascii=False),
                )

            return products
        except Exception as exc:
            logger.error("Error performing lexical search: %s", exc)
            return []

    @staticmethod
    def _extract_product_code_tokens(text: str) -> List[str]:
        if not text:
            return []

        tokens: List[str] = []
        seen: set[str] = set()
        pattern = r"[A-Za-z0-9\u06F0-\u06F9]+(?:[-_][A-Za-z0-9\u06F0-\u06F9]+)*"

        for match in re.finditer(pattern, text):
            candidate = match.group(0)
            normalized_candidate = SearchAgent._convert_persian_digits(candidate)

            def add_token(value: str) -> None:
                if value and any(ch.isdigit() for ch in value) and value not in seen:
                    seen.add(value)
                    tokens.append(value)

            add_token(candidate)
            add_token(normalized_candidate)

        return tokens

    def _normalize_for_match(self, text: str) -> str:
        return self._convert_persian_digits(text).lower()

    def _extract_query_keywords(
        self, cleaned_query: str, code_tokens: List[str]
    ) -> List[str]:
        if not cleaned_query:
            return []

        normalized_codes = {self._normalize_for_match(token) for token in code_tokens if token}
        stopwords = {
            "سلام",
            "پس",
            "کرایه",
            "اگر",
            "موجود",
            "دارید",
            "لطفا",
            "لطفاً",
            "ممنون",
            "ممنونم",
            "تشکر",
            "راهنمایی",
            "کنید",
            "هستم",
            "میخوام",
            "می‌خوام",
            "میخواهم",
            "می‌خواهم",
        }

        tokens = re.findall("[A-Za-z0-9؀-ۿ]+", cleaned_query)
        keywords: List[str] = []
        seen: set[str] = set()

        for token in tokens:
            normalized = self._normalize_for_match(token)
            if len(normalized) < 2:
                continue
            if normalized in normalized_codes:
                continue
            if normalized in stopwords:
                continue
            if normalized in seen:
                continue
            seen.add(normalized)
            keywords.append(normalized)

        return keywords

    def _score_product_match(
        self,
        product_title: str,
        code_tokens: List[str],
        keyword_tokens: List[str],
    ) -> float:
        if not product_title:
            return 0.0

        normalized_title = self._normalize_for_match(product_title)
        unique_codes = [
            self._normalize_for_match(token)
            for token in code_tokens
            if token
        ]
        dedup_codes: List[str] = []
        seen_codes: set[str] = set()
        for code in unique_codes:
            if code and code not in seen_codes:
                seen_codes.add(code)
                dedup_codes.append(code)

        score = 0.0
        if dedup_codes:
            code_hits = sum(1 for code in dedup_codes if code in normalized_title)
            if code_hits == len(dedup_codes):
                score += 120.0
            elif code_hits:
                score += 60.0 * (code_hits / len(dedup_codes))
            else:
                score -= 40.0

        keyword_hits = sum(1 for keyword in keyword_tokens if keyword and keyword in normalized_title)
        score += keyword_hits * 10.0

        return score


    def _format_product_hit(
        self,
        hit: Dict[str, Any],
        rank: int,
        debug_mode: bool,
        debug_source: str,
    ) -> Optional[Dict[str, Any]]:
        source = hit.get("_source", {})
        product_id = source.get("id")
        if not product_id:
            return None

        product_title = source.get(
            "persian_name",
            source.get("english_name", "نامشخص"),
        )
        product_data: Dict[str, Any] = {
            "product_id": product_id,
            "product_title": product_title,
        }

        if debug_mode:
            product_data["_debug_score"] = hit.get("_score", 0)
            product_data["_debug_rank"] = rank
            product_data["_debug_source"] = debug_source
            product_data["_debug_full_source"] = source

        return product_data

    def _vector_search(
        self, embedding: List[float], top_k: int = 3
    ) -> List[Dict[str, Any]]:
        if not self.es_client or not embedding:
            return []

        debug_mode = os.getenv("DEBUG", "false").lower() in ("true", "1", "yes", "on")

        try:
            index_name = os.getenv("ELASTICSEARCH_INDEX", "products_embeddings")
            query_body = {
                "knn": {
                    "field": "embedding",
                    "query_vector": embedding,
                    "k": top_k,
                    "num_candidates": top_k * 3,
                },
                "_source": {"excludes": ["embedding"]},
                "size": top_k,
            }

            if debug_mode:
                logger.info(
                    "Vector search query body: %s",
                    json.dumps(query_body, indent=2),
                )

            result = self.es_client.search(index=index_name, body=query_body)
            hits = result.get("hits", {}).get("hits", [])

            if debug_mode:
                logger.info("Vector search returned %d hits", len(hits))
                logger.info(
                    "Raw Elasticsearch response hits: %s",
                    json.dumps(hits, indent=2, ensure_ascii=False),
                )

            products: List[Dict[str, Any]] = []
            for i, hit in enumerate(hits):
                product_data = self._format_product_hit(
                    hit,
                    i + 1,
                    debug_mode,
                    "vector",
                )
                if not product_data:
                    continue

                if debug_mode:
                    logger.info(
                        "Vector product %d: ID=%s, Score=%.4f, Title=%s",
                        i + 1,
                        product_data["product_id"],
                        product_data.get("_debug_score", 0.0),
                        product_data["product_title"],
                    )

                products.append(product_data)

            if debug_mode:
                logger.info(
                    "Final vector search products: %s",
                    json.dumps(products, indent=2, ensure_ascii=False),
                )

            return products
        except Exception as exc:
            logger.error("Error performing vector search: %s", exc)
            return []

    @staticmethod
    def _build_refinement_prompt(
        cleaned_query: str, products: List[Dict[str, Any]]
    ) -> str:
        products_json = json.dumps(products, ensure_ascii=False)
        prompt = """
You are a Persian product matching expert. Your task is to find the best matching product based on ALL identifying information in the query, with special focus on product codes/models.

Query: "{cleaned_query}"
Products: {products_json}

Matching Strategy:
1. First Priority - Exact Code/Model Match:
   - Look for EXACT matches of product codes (e.g., "مدل 122", "کد GE9845", "A52")
   - Product codes can appear in various formats:
     * "مدل XXX" or "model XXX"
     * "کد XXX" or "code XXX"
     * Standalone alphanumeric codes
   - The code in the product title might be formatted differently (with/without spaces, dashes, etc.)

2. Second Priority - Complete Product Name Match:
   - If no code exists, match based on the complete product description
   - Consider all key attributes: brand, type, material, size, color, features

3. Scoring Rules:
   - EXACT code match = highest priority (even if other attributes differ slightly)
   - When multiple products have the same code, prefer the one with more matching attributes
   - For products without codes, use similarity of full product name

Additional Matching Rule:
- If multiple products share the same exact model/code, then rank them by overall similarity of the full query text with the product title (e.g., using number of overlapping attributes such as size, capacity, color, brand).
- The product with both exact code match AND the highest attribute similarity should be selected as the top_product_id.


Important Persian-specific Considerations:
- "مدل" means "model"
- "کد" means "code"
- Numbers can be in Persian (۰۱۲۳۴۵۶۷۸۹) or English (0123456789)
- Codes might have different formatting (122 vs ۱۲۲, GE9845 vs GE-9845)

Return Format:
{{
  "top_product_id": "product_id_of_best_match",
  "products": [
    {{
      "product_id": "best_match_id",
      "product_title": "best_match_title"
    }},
    {{
      "product_id": "second_best_id",
      "product_title": "second_best_title"
    }},
    {{
      "product_id": "third_best_id",
      "product_title": "third_best_title"
    }}
  ]
}}

Examples:

Query: "ساعت دیواری مدرن فلزی سایز 60 مدل 122"
Products: [
  {{"product_id": "vbptlg", "product_title": "ساعت دیواری مدرن فلزی مدل 122 سایز 60"}},
  {{"product_id": "ceohgl", "product_title": "ساعت دیواری مدرن فلزی سایز 60"}}
]
Return:
{{
  "top_product_id": "vbptlg",
  "products": [
    {{"product_id": "vbptlg", "product_title": "ساعت دیواری مدرن فلزی مدل 122 سایز 60"}},
    {{"product_id": "ceohgl", "product_title": "ساعت دیواری مدرن فلزی سایز 60"}}
  ]
}}

Query: "آبمیوه گیری جنرال مدل GE9845"
Products: [
  {{"product_id": "abc123", "product_title": "آبمیوه گیری جنرال GE9845 چند کاره"}},
  {{"product_id": "def456", "product_title": "آبمیوه گیری جنرال مدل GE9840"}}
]
Return:
{{
  "top_product_id": "abc123",
  "products": [
    {{"product_id": "abc123", "product_title": "آبمیوه گیری جنرال GE9845 چند کاره"}},
    {{"product_id": "def456", "product_title": "آبمیوه گیری جنرال مدل GE9840"}}
  ]
}}

Now process the given query and products:"""
        return prompt.format(cleaned_query=cleaned_query, products_json=products_json)


_search_agent: Optional[SearchAgent] = None


def get_search_agent() -> SearchAgent:
    global _search_agent
    if _search_agent is None:
        _search_agent = SearchAgent()
    return _search_agent


def initialize_search_system() -> bool:
    agent = get_search_agent()
    return agent.is_ready()


def run_product_search(query: str, top_k: int = 3) -> Dict[str, Any]:
    agent = get_search_agent()
    return agent.process_query(query, top_k=top_k)
