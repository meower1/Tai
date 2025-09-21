from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from elasticsearch import Elasticsearch
import openai

from app.services.product_qna import get_feature_agent

load_dotenv()

logger = logging.getLogger(__name__)


class SearchAgent:
    """AI-powered search agent that orchestrates product retrieval scenarios."""

    def __init__(self) -> None:
        self.es_client: Optional[Elasticsearch] = None
        self.openai_client: Optional[openai.OpenAI] = None
        self.feature_agent = get_feature_agent()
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
        logger.info("Processing query: %s", raw_query)

        query_analysis = self._analyze_query(raw_query)
        cleaned_query = query_analysis["cleaned_query"]
        embedding = self._generate_embedding(cleaned_query)

        if not embedding:
            return self._empty_result(query_analysis)

        products = self._vector_search(embedding, top_k=top_k)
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
        }

        if query_analysis["contains_product_code"] and products:
            result = self._refine_product_code_results(result)
            top_id = result.get("top_product_id")
            if top_id:
                result["base_random_keys"] = [top_id]
            else:
                result["base_random_keys"] = []

            if query_analysis["asked_extra_features"] and result["top_product_id"]:
                feature_answer = self._answer_feature_question(
                    result["top_product_id"], raw_query
                )
                if feature_answer:
                    result["message"] = feature_answer
                    result["base_random_keys"] = []
                    result["member_random_keys"] = []
        elif query_analysis["asked_extra_features"] and result["top_product_id"]:
            feature_answer = self._answer_feature_question(
                result["top_product_id"], raw_query
            )
            if feature_answer:
                result["message"] = feature_answer
                result["base_random_keys"] = []
                result["member_random_keys"] = []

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
        }

    def _answer_feature_question(self, product_id: str, query: str) -> Optional[str]:
        if not self.feature_agent:
            return None
        try:
            return self.feature_agent.answer_product_question(product_id, query)
        except Exception as exc:  # Defensive guard; feature agent logs details
            logger.error("Error answering feature question: %s", exc)
            return None

    def _refine_product_code_results(
        self, initial_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        if not self.openai_client:
            return initial_result

        prompt = self._build_refinement_prompt(
            initial_result["cleaned_query"], initial_result["products"]
        )

        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4.1-nano",
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
            )
            response_text = response.choices[0].message.content.strip()
            refined_result = json.loads(response_text)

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

            if isinstance(refined_products, list):
                for item in refined_products:
                    if not isinstance(item, dict):
                        continue
                    product_id = item.get("product_id")
                    if not product_id or product_id in seen_ids:
                        continue
                    product_title = item.get("product_title") or title_for(product_id)
                    normalized_products.append(
                        {
                            "product_id": product_id,
                            "product_title": product_title,
                        }
                    )
                    seen_ids.add(product_id)

            for item in initial_result["products"]:
                product_id = item.get("product_id")
                if product_id and product_id not in seen_ids:
                    normalized_products.append(item)
                    seen_ids.add(product_id)

            if not normalized_products:
                normalized_products = initial_result["products"]

            refined_top = refined_result.get("top_product_id")

            result = {
                **initial_result,
                "top_product_id": refined_top or initial_result.get("top_product_id"),
                "products": normalized_products,
            }
            top_id = result.get("top_product_id")
            result["base_random_keys"] = [top_id] if top_id else []
            return result

        except (json.JSONDecodeError, Exception) as exc:
            logger.error("Error refining product code results: %s", exc)
            return initial_result

    def _analyze_query(self, raw_query: str) -> Dict[str, Any]:
        if not self.openai_client:
            return {
                "cleaned_query": self._convert_persian_digits(raw_query.strip()),
                "contains_product_code": False,
                "asked_extra_features": False,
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
            return {
                "cleaned_query": cleaned,
                "contains_product_code": bool(
                    result.get("contains_product_code", False)
                ),
                "asked_extra_features": bool(result.get("asked_extra_features", False)),
            }
        except (json.JSONDecodeError, Exception) as exc:
            logger.error("Error analyzing query: %s", exc)
            return {
                "cleaned_query": self._convert_persian_digits(raw_query.strip()),
                "contains_product_code": False,
                "asked_extra_features": False,
            }

    @staticmethod
    def _build_analysis_prompt(raw_query: str) -> str:
        return f"""
Clean the Persian product query by removing greetings, fillers, formal request phrases, and slang words.
Convert any Persian digits (۰۱۲۳۴۵۶۷۸۹) to English digits (0123456789).

Rules:

Remove: سلام، داداشم، لطفاً، میخوام، ممنون، تشکر، درخواست، محصول، درخواست محصول

Keep product codes, brands, colors, sizes, and descriptive product attributes (e.g., color, material, size, shipping option).

Labeling:

contains_product_code = true
→ If the query includes a product code, model, or specific name (e.g., A52, کد 225). Otherwise, false.

asked_extra_features = true
→ Set to true only if the user explicitly asks for information about product features, such as:

Price, minimum/maximum price

Warranty

Number of shops or stock status

Availability in a specific city or region

→ If features are only mentioned as product description (e.g., “3-seater”, “multiple colors”, “can be shipped nationwide”), this is part of the cleaned_query and does not count as extra features.
Shipping/payment terms such as «پس‌ کرایه», «ارسال رایگان», «تحویل فوری» are not extra feature questions.
Treat them as descriptive attributes of the product and keep them inside cleaned_query.
They must not activate asked_extra_features.

Output format:

{{
    "cleaned_query": "cleaned Persian product name",
    "contains_product_code": true/false,
    "asked_extra_features": true/false
}}

Examples:

Input: سلام من یه میز قهوه ای کد ۲۲۵ میخوام داداشم
Output: {{"cleaned_query": "میز قهوه ای کد 225", "contains_product_code": true, "asked_extra_features": false}}

Input: لطفاً گوشی سامسونگ A۵۲ برام پیدا کن
Output: {{"cleaned_query": "گوشی سامسونگ A52", "contains_product_code": true, "asked_extra_features": false}}

Input: درخواست محصول فلاور بگ شامل رز سفید، آفتابگردان، عروس و ورونیکا
Output: {{"cleaned_query": "فلاور بگ شامل رز سفید، آفتابگردان، عروس و ورونیکا", "contains_product_code": false, "asked_extra_features": false}}

Input: کمترین قیمت گوشی سامسونگ A54 رو برام پیدا کن
Output: {{"cleaned_query": "گوشی سامسونگ A54", "contains_product_code": true, "asked_extra_features": true}}

Input: یه کفش آدیداس مشکی میخوام
Output: {{"cleaned_query": "کفش آدیداس مشکی", "contains_product_code": false, "asked_extra_features": false}}

Input: پاف نیمکت انتظار سه نفره با ستون‌بندی اسفنج مبلی و رنگ‌بندی مختلف که امکان ارسال به سراسر ایران دارد
Output: {{"cleaned_query": "پاف نیمکت انتظار سه نفره با ستون‌بندی اسفنج مبلی و رنگ‌بندی مختلف امکان ارسال به سراسر ایران", "contains_product_code": false, "asked_extra_features": false}}

Input: {raw_query}
Output:"""

    def _generate_embedding(self, text: str) -> List[float]:
        if not self.openai_client or not text.strip():
            return []

        try:
            response = self.openai_client.embeddings.create(
                model="text-embedding-3-small",
                input=text.strip(),
            )
            return response.data[0].embedding
        except Exception as exc:
            logger.error("Error generating embedding: %s", exc)
            return []

    def _vector_search(
        self, embedding: List[float], top_k: int = 3
    ) -> List[Dict[str, Any]]:
        if not self.es_client or not embedding:
            return []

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
            result = self.es_client.search(index=index_name, body=query_body)
            hits = result.get("hits", {}).get("hits", [])
            products: List[Dict[str, Any]] = []
            for hit in hits:
                source = hit.get("_source", {})
                products.append(
                    {
                        "product_id": source.get("id"),
                        "product_title": source.get(
                            "persian_name", source.get("english_name", "نامشخص")
                        ),
                    }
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
        return f"""
You are a product matching expert. Your task is to find the best matching product based on the product code/model in the query.

Query: "{cleaned_query}"
Products: {products_json}

Instructions:
1. Extract the product code/model from the query (look for patterns like G0231, A52, etc.)
2. Compare this code with the product_title of each product
3. Find the EXACT match or closest match based on the code
4. Sort products by relevance (best match first)
5. Return the top_product_id (the product_id of the best match)

IMPORTANT: Focus primarily on matching the product code/model numbers exactly.

Return ONLY valid JSON in this exact format:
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

Example:
Query: "تابلو نقاشی هدیه هنری مدل G0231"
Products: [
  {{"product_id": "huwvhv", "product_title": "تابلو نقاشی هدیه هنری – G0230"}},
  {{"product_id": "swokwl", "product_title": "تابلو نقاشی هدیه هنری – G0231"}}
]

You should return:
{{
  "top_product_id": "swokwl",
  "products": [
    {{"product_id": "swokwl", "product_title": "تابلو نقاشی هدیه هنری – G0231"}},
    {{"product_id": "huwvhv", "product_title": "تابلو نقاشی هدیه هنری – G0230"}}
  ]
}}

Now process the given query and products:"""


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
