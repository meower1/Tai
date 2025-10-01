from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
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
            # Proper SSL verification - nginx should pass through X-Elastic-Product header
            self.es_client = Elasticsearch(
                hosts=[es_host],
                basic_auth=(es_user, es_password),
                verify_certs=True,  # Enable SSL verification for production security
                request_timeout=30,
                retry_on_timeout=True,
                max_retries=3,
            )
            logger.info("Elasticsearch client initialized for search agent")
        elif es_host:
            self.es_client = Elasticsearch(
                hosts=[es_host],
                verify_certs=True,
            )
            logger.info(
                "Elasticsearch client initialized without auth for search agent"
            )
        else:
            logger.warning("Elasticsearch URL not configured; product search disabled")

        api_key = os.getenv("GITHUB_TOKEN")
        base_url = os.getenv("GITHUB_MODELS_BASE_URL", "https://models.github.ai/inference")

        if api_key:
            self.openai_client = openai.OpenAI(
                api_key=api_key,
                base_url=base_url,
            )
            logger.info("GitHub Models client initialized for search agent")
        else:
            logger.warning("GITHUB_TOKEN not provided; search analysis disabled")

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
        interactive_flag = query_analysis.get("interactive_question", False)
        if interactive_flag:
            logger.info(
                "Query flagged for interactive assistance: %s",
                raw_query,
            )

        if query_analysis.get("compares_products"):
            comparison_result = self._handle_product_comparison(
                raw_query, query_analysis
            )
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
            "interactive_question": query_analysis.get("interactive_question", False),
        }

        if debug_mode:
            logger.info(
                "Initial result before processing: %s",
                json.dumps(result, indent=2, ensure_ascii=False),
            )

        if query_analysis["contains_product_code"] and products:
            if debug_mode:
                logger.info("Product code detected, applying refinement...")

            should_refine = self._should_refine_product_code_results(result)
            if debug_mode and not should_refine:
                logger.info(
                    "Skipping refinement because top product already satisfies code tokens"
                )

            if should_refine:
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
            product_count = len(result.get("products", []))
            limit = (
                min(product_count, top_k if top_k > 0 else product_count, 5)
                if product_count
                else 0
            )

            related_entities = self._collect_related_entities_for_logging(
                result.get("products", []), limit
            )

            if related_entities:
                result["debug_related_entities"] = related_entities

            result_for_logging = dict(result)
            if related_entities:
                result_for_logging["debug_related_entities"] = related_entities

            logger.info(
                "Final processing result: %s",
                json.dumps(result_for_logging, indent=2, ensure_ascii=False),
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
            "interactive_question": query_analysis.get("interactive_question", False),
        }

    def _answer_feature_question(self, product_id: str, query: str) -> Optional[str]:
        if not self.feature_agent:
            return None
        try:
            return self.feature_agent.answer_product_question(product_id, query)
        except Exception as exc:  # Defensive guard; feature agent logs details
            logger.error("Error answering feature question: %s", exc)
            return None

    def _handle_product_comparison(
        self, raw_query: str, query_analysis: Dict[str, Any]
    ) -> Optional[Dict[str, Any]]:
        candidates: List[Dict[str, Any]] = []
        prefetched_records: Dict[str, Dict[str, Any]] = {}
        for item in query_analysis.get("compared_products", []):
            if not isinstance(item, dict) or not item.get("product_id"):
                continue

            product_id = item["product_id"]
            record = item.get("product_record")
            if record:
                prefetched_records[product_id] = record
                lowered = product_id.lower()
                if lowered not in prefetched_records:
                    prefetched_records[lowered] = record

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
            product_ids,
            raw_query,
            prefetched_records=prefetched_records if prefetched_records else None,
        )

        if not comparison_response or not isinstance(
            comparison_response.get("message"), str
        ):
            logger.error(
                "Comparison agent returned invalid response: %s", comparison_response
            )
            return None

        best_id = comparison_response.get("best_product_id")
        if best_id not in product_ids:
            logger.warning("Comparison agent best id not among candidates: %s", best_id)
            best_id = None

        products_list = self._collect_comparison_products(candidates)

        comparison_records = comparison_response.get("records")
        records_by_id = {}
        if isinstance(comparison_records, list):
            for record in comparison_records:
                product_id = record.get("product_id")
                if product_id:
                    records_by_id[product_id] = record

        comparison_details: List[Dict[str, Any]] = []
        for candidate, product_id in zip(candidates, product_ids):
            record_data = records_by_id.get(product_id, {})
            comparison_details.append(
                {
                    "input_cleaned_query": candidate.get("cleaned_query"),
                    "top_product_id": product_id,
                    "search_results": (candidate.get("products", []) or [])[:3],
                    "extra_features": record_data.get("extra_features", {}),
                    "members": record_data.get("members_data", []),
                    "shops": record_data.get("shops_lookup", {}),
                    "cities": record_data.get("cities_lookup", {}),
                    "summary": record_data.get("summary", {}),
                    "member_rows": record_data.get("member_rows", []),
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
            "interactive_question": query_analysis.get("interactive_question", False),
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

    def _collect_related_entities_for_logging(
        self, products: List[Dict[str, Any]], limit: int
    ) -> Dict[str, Any]:
        """Load members, shops, and cities for the top products for debug logging."""

        if not self.feature_agent or not products or limit <= 0:
            return {}

        related: Dict[str, Any] = {}
        processed = 0

        for product in products:
            if processed >= limit:
                break

            product_id = product.get("product_id")
            if not product_id or product_id in related:
                continue

            try:
                record = self.feature_agent.get_product_by_id(product_id)
            except (
                Exception
            ) as exc:  # Defensive guard: log and continue on lookup failures
                logger.error(
                    "Error retrieving product %s for logging: %s", product_id, exc
                )
                continue

            if not record:
                continue

            members_keys_raw = record.get("members", [])
            if isinstance(members_keys_raw, list):
                members_keys = [key for key in members_keys_raw if isinstance(key, str)]
            elif isinstance(members_keys_raw, str):
                members_keys = [members_keys_raw]
            else:
                members_keys = []

            try:
                members_data = (
                    self.feature_agent.get_members_data(members_keys)
                    if members_keys
                    else []
                )
            except Exception as exc:
                logger.error(
                    "Error retrieving members for product %s: %s", product_id, exc
                )
                members_data = []

            try:
                members_data = json.loads(
                    json.dumps(members_data, ensure_ascii=False, default=str)
                )
            except (TypeError, ValueError):
                members_data = []

            unique_shop_ids: List[str] = []
            for member in members_data:
                shop_id = member.get("shop_id")
                if shop_id is None:
                    continue
                shop_key = str(shop_id)
                if shop_key not in unique_shop_ids:
                    unique_shop_ids.append(shop_key)

            try:
                shops_lookup = (
                    self.feature_agent.get_shops_lookup(unique_shop_ids)
                    if unique_shop_ids
                    else {}
                )
            except Exception as exc:
                logger.error(
                    "Error retrieving shops for product %s: %s", product_id, exc
                )
                shops_lookup = {}

            try:
                shops_lookup = json.loads(
                    json.dumps(shops_lookup, ensure_ascii=False, default=str)
                )
            except (TypeError, ValueError):
                shops_lookup = {}

            unique_city_ids: List[str] = []
            for shop in shops_lookup.values():
                city_id = shop.get("city_id")
                if city_id is None:
                    continue
                city_key = str(city_id)
                if city_key not in unique_city_ids:
                    unique_city_ids.append(city_key)

            try:
                cities_lookup = (
                    self.feature_agent.get_cities_lookup(unique_city_ids)
                    if unique_city_ids
                    else {}
                )
            except Exception as exc:
                logger.error(
                    "Error retrieving cities for product %s: %s", product_id, exc
                )
                cities_lookup = {}

            try:
                cities_lookup = json.loads(
                    json.dumps(cities_lookup, ensure_ascii=False, default=str)
                )
            except (TypeError, ValueError):
                cities_lookup = {}

            related[product_id] = {
                "product_title": product.get("product_title"),
                "member_keys": members_keys,
                "members": members_data,
                "shops_lookup": shops_lookup,
                "cities_lookup": cities_lookup,
            }

            processed += 1

        return related

    def _fetch_products_by_identifiers(
        self, identifiers: List[str]
    ) -> List[Dict[str, Any]]:
        if not identifiers or not self.es_client:
            return []

        results: List[Dict[str, Any]] = []
        index_name = os.getenv("ELASTICSEARCH_INDEX", "products_embeddings")
        seen: set[str] = set()

        for identifier in identifiers:
            if not identifier:
                continue

            candidates = [identifier]
            lower_identifier = identifier.lower()
            if lower_identifier != identifier:
                candidates.append(lower_identifier)

            fetched = None
            for candidate in candidates:
                if candidate in seen:
                    fetched = None
                    break
                try:
                    doc = self.es_client.get(index=index_name, id=candidate)
                    source = doc.get("_source")
                except Exception:
                    continue
                if not source:
                    continue
                title = (
                    source.get("persian_name")
                    or source.get("english_name")
                    or candidate
                )
                fetched = {
                    "product_id": candidate,
                    "product_title": title,
                }
                break

            if fetched:
                seen.add(fetched["product_id"])
                results.append(fetched)

        return results

    def _resolve_product_for_comparison(
        self, cleaned_query: str, contains_product_code: bool
    ) -> Optional[Dict[str, Any]]:
        prefetched_record: Optional[Dict[str, Any]] = None

        if self.feature_agent:
            direct_ids = self._extract_explicit_identifiers(cleaned_query)
            for candidate in direct_ids:
                normalized_candidates = [candidate]
                lowered = candidate.lower()
                if lowered not in normalized_candidates:
                    normalized_candidates.append(lowered)

                fetched_record: Optional[Dict[str, Any]] = None
                resolved_id: Optional[str] = None

                for candidate_id in normalized_candidates:
                    try:
                        fetched_record = self.feature_agent.get_product_by_id(candidate_id)
                    except Exception as exc:
                        logger.error(
                            "Error retrieving product %s during comparison resolution: %s",
                            candidate_id,
                            exc,
                        )
                        fetched_record = None
                    if fetched_record:
                        resolved_id = fetched_record.get("id") or candidate_id
                        break

                if fetched_record and resolved_id:
                    prefetched_record = fetched_record
                    product_title = (
                        fetched_record.get("persian_name")
                        or fetched_record.get("english_name")
                        or ""
                    )
                    return {
                        "product_id": resolved_id,
                        "product_title": product_title,
                        "products": [
                            {
                                "product_id": resolved_id,
                                "product_title": product_title,
                            }
                        ],
                        "cleaned_query": cleaned_query,
                        "contains_product_code": contains_product_code,
                        "product_record": prefetched_record,
                    }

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

        if contains_product_code and self._should_refine_product_code_results(
            interim_result
        ):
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

        if self.feature_agent and top_product_id:
            try:
                prefetched_record = self.feature_agent.get_product_by_id(top_product_id)
            except Exception as exc:
                logger.error(
                    "Error retrieving product %s during comparison resolution: %s",
                    top_product_id,
                    exc,
                )
                prefetched_record = None

        return {
            "product_id": top_product_id,
            "product_title": product_title,
            "products": interim_result.get("products", []),
            "cleaned_query": cleaned_query,
            "contains_product_code": contains_product_code,
            "product_record": prefetched_record,
        }

    def _should_refine_product_code_results(self, result: Dict[str, Any]) -> bool:
        if not result:
            return False

        cleaned_query = result.get("cleaned_query", "")
        code_tokens = self._extract_product_code_tokens(cleaned_query)
        explicit_ids = self._extract_explicit_identifiers(cleaned_query)
        for identifier in explicit_ids:
            if identifier not in code_tokens:
                code_tokens.append(identifier)

        top_product_id = result.get("top_product_id")
        normalized_tokens = [
            self._normalize_for_match(token) for token in code_tokens if token
        ]

        normalized_top_id = (
            self._normalize_for_match(str(top_product_id)) if top_product_id else ""
        )

        if normalized_top_id and normalized_tokens:
            if normalized_top_id in normalized_tokens:
                return False

            unique_tokens: List[str] = []
            seen_tokens: set[str] = set()
            for token in normalized_tokens:
                if token and token not in seen_tokens:
                    seen_tokens.add(token)
                    unique_tokens.append(token)

            if (
                len(unique_tokens) == 1
                and len(unique_tokens[0]) == 6
                and re.fullmatch(r"[a-z0-9]{6}", unique_tokens[0])
                and unique_tokens[0] == normalized_top_id
            ):
                return False

            if all(token.isdigit() for token in unique_tokens):
                # If every token is purely numeric, treat them as soft clues. As long as
                # at least one other signal (e.g. explicit identifier) selected the top
                # product, we can skip refinement.
                return False

        if not normalized_tokens:
            return True

        products = result.get("products", []) or []
        top_product: Optional[Dict[str, Any]] = None

        if top_product_id:
            for item in products:
                if item.get("product_id") == top_product_id:
                    top_product = item
                    break

        if top_product is None and products:
            top_product = products[0]

        if not top_product:
            return True

        title = top_product.get("product_title") or ""
        normalized_title = self._normalize_for_match(title)
        if not normalized_title:
            return True

        for token in normalized_tokens:
            if not self._token_present(normalized_title, token):
                return True

        return False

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

        products_for_prompt = self._prepare_products_for_refinement(
            initial_result.get("products", [])
        )

        if debug_mode:
            logger.info(
                "Products prepared for refinement prompt: %s",
                json.dumps(products_for_prompt, indent=2, ensure_ascii=False),
            )

        if not products_for_prompt:
            if debug_mode:
                logger.warning(
                    "No products available for refinement prompt; using initial results"
                )
            return initial_result

        prompt = self._build_refinement_prompt(
            initial_result["cleaned_query"], products_for_prompt
        )

        if debug_mode:
            logger.info("Refinement prompt sent to OpenAI: %s", prompt)

        try:
            def _call_refinement() -> Any:
                # Use nano model for fast refinement with timeout
                chat_model = os.getenv("GITHUB_CHAT_MODEL_NANO", "openai/gpt-4.1-nano")
                return self.openai_client.chat.completions.create(
                    model=chat_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                )

            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(_call_refinement)
                try:
                    response = future.result(timeout=3.0)
                except FuturesTimeoutError:
                    future.cancel()
                    if debug_mode:
                        logger.warning(
                            "Refinement call exceeded 3.0s timeout; using initial results"
                        )
                    return initial_result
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
                "interactive_question": False,
                "compares_products": False,
                "compared_products": [],
            }

        prompt = self._build_analysis_prompt(raw_query)

        try:
            # Use mini model for comprehensive query analysis
            chat_model = os.getenv("GITHUB_CHAT_MODEL_MINI", "openai/gpt-4.1-mini")
            response = self.openai_client.chat.completions.create(
                model=chat_model,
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
                limited_targets = comparison_targets[:2]
                ordered_results: List[Optional[Dict[str, Any]]] = [None] * len(
                    limited_targets
                )

                with ThreadPoolExecutor(max_workers=len(limited_targets) or 1) as executor:
                    future_pairs = [
                        (
                            idx,
                            executor.submit(
                                self._resolve_product_for_comparison,
                                target["cleaned_query"],
                                target["contains_product_code"],
                            ),
                        )
                        for idx, target in enumerate(limited_targets)
                    ]

                    for idx, future in future_pairs:
                        try:
                            resolved = future.result()
                        except Exception as exc:
                            logger.error(
                                "Error resolving comparison target '%s': %s",
                                limited_targets[idx]["cleaned_query"],
                                exc,
                            )
                            resolved = None
                        if resolved:
                            ordered_results[idx] = resolved

                comparison_results = [result for result in ordered_results if result]

            if len(comparison_results) < 2:
                compares_products = False
                comparison_results = []

            asked_extra_features = bool(result.get("asked_extra_features", False))
            if compares_products:
                asked_extra_features = False

            interactive_question = bool(result.get("interactive_question", False))
            if interactive_question and result.get("contains_product_code"):
                interactive_question = False

            return {
                "cleaned_query": cleaned,
                "contains_product_code": bool(
                    result.get("contains_product_code", False)
                ),
                "asked_extra_features": asked_extra_features,
                "interactive_question": interactive_question,
                "compares_products": compares_products,
                "compared_products": comparison_results,
            }
        except (json.JSONDecodeError, Exception) as exc:
            logger.error("Error analyzing query: %s", exc)
            return {
                "cleaned_query": self._convert_persian_digits(raw_query.strip()),
                "contains_product_code": False,
                "asked_extra_features": False,
                "interactive_question": False,
                "compares_products": False,
                "compared_products": [],
            }

    @staticmethod
    def _build_analysis_prompt(raw_query: str) -> str:
        prompt = """
Task:
Clean and analyze Persian product queries by removing unnecessary words while preserving product-specific information.
Convert any Persian digits (۰۱۲۳۴۵۶۷۸۹) to English digits (0123456789).
Detect high-level shopping assistance requests where the user asks for help finding the right product or seller without specifying an exact item.

Cleaning Rules:
- Remove only lightweight greetings/fillers: سلام, داداش, داداشم, لطفا, لطفاً, ممنون, ممنونم, تشکر, متشکرم, خواهشمندم
- Remove trailing request phrases while keeping product attributes: "را می‌خواهم", "می‌خواهم", "می‌خوام", "میخوام", "میخواهم", "برای من", "برایم", "تهیه کنید", "نیاز دارم", "لطفاً ارسال کنید", "ممنون می‌شوم"
- When these phrases appear mid-sentence, strip the polite/request wording but retain adjacent product descriptors.

Normalization:
- Remove zero-width joiners or hidden characters (e.g., U+200C) and redundant punctuation.
- Collapse multiple spaces and trim leading/trailing spaces.
- Prefer ordering as: product core → color/material → size/capacity → quantity → shipping attributes.
- Keep measurement words but simplify connectors, e.g., convert "با ارتفاع 25 سانتی‌متر که 1 عددی است" → "25 سانتی 1 عددی".

Retention Rules (NEVER drop these):
- Product codes/models (کد / مدل / alphanumeric identifiers like GE9845, KD-33, A52)
- Brand names and series names.
- Specifications (سایز، ارتفاع، ظرفیت، وزن، ابعاد، تعداد، ولتاژ ...).
- Colors, materials, styles, decorative descriptors.
- Packaging/unit counts (تعداد، بسته، عددی).
- Shipping/payment descriptors that users explicitly asked for (پس کرایه، ارسال رایگان، ارسال به سراسر ایران).

Product Code Detection (contains_product_code = true):
Set to true if query contains ANY of these patterns:
- "کد" followed by numbers/letters (کد 225, کد GE9845)
- "مدل" followed by numbers/letters (مدل 122, مدل A52)
- Standalone alphanumeric product codes (A52, GE9845, KD-33, J131)
- Product identifiers formatted like serials/IDs (شناسه kdihkn)

Feature Question Detection (asked_extra_features = true):
Set to true ONLY for explicit questions that use interrogative words, question marks, or clearly request factual attributes:
- Price questions: "قیمت چقدر است؟", "چند تومان؟", "کمترین قیمت", "متوسط قیمت"
- Feature/specification questions: "از چه موادی ساخته شده؟", "چه رنگی است؟", "ابعاد چقدر است؟", "تراکم ... چقدر است؟", "متراژ ... چقدر است؟"
- Availability questions: "چند فروشگاه دارد؟", "در کدام شهر موجود است؟", "کجا موجود است؟"
- Normalize by removing city/location references when cleaning the query string: delete phrases such as "در شهر تهران", "در قم", "در اصفهان", regional mentions, or "فروشگاه در [location]" while keeping the product itself.

Set asked_extra_features to false when the user simply states preferences or conditional phrases without asking an explicit question (e.g., "اگر موجود دارید").

Interactive question detection (interactive_question = true):
- Set to true only when the user explicitly asks for guidance, comparisons, or recommendations (e.g., "کمکم کن", "چه گزینه‌ای پیشنهاد می‌دی؟", "بهترین انتخاب").
- Require conversational intent markers such as direct questions to the assistant, expressions of uncertainty, or multiple alternative options that need evaluation.
- Keep false when the user describes a concrete item to purchase with specific attributes, ingredients, or components, even if no model code is present (e.g., "درخواست محصول فلاور بگ شامل رز سفید، آفتابگردان، عروس و ورونیکا").
- Keep false for straightforward shopping lists or single-product build requirements where the user already specifies what should be included.
- If both specific attributes and vague helper wording appear, prefer false unless the user explicitly requests advice or a comparison.
- When true, still clean the query but do not fabricate details.

Product Comparison Detection (compares_products = true):
- Detect when the user explicitly compares or contrasts exactly two distinct products.
- Preserve every identifier for each product (names, model codes, attributes) in its own cleaned_query entry.
- Populate compared_products with TWO objects of the form {"cleaned_query": "...", "contains_product_code": true/false}.
- When compares_products is true, force asked_extra_features to false.
- If you cannot confidently extract two products, set compares_products to false and return an empty compared_products list.

Output Format:
{
    "cleaned_query": "cleaned Persian product name",
    "contains_product_code": true/false,
    "asked_extra_features": true/false,
    "interactive_question": true/false,
    "compares_products": true/false,
    "compared_products": [
        {"cleaned_query": "product A", "contains_product_code": true/false},
        {"cleaned_query": "product B", "contains_product_code": true/false}
    ]
}

Examples:

Input: سلام، من به دنبال خرید ساعت دیواری مدرن فلزی سایز 60 مدل 122 هستم. (پس کرایه) اگر موجود دارید لطفا راهنمایی کنید. ممنون.
Output: {"cleaned_query": "ساعت دیواری مدرن فلزی سایز 60 مدل 122 پس کرایه", "contains_product_code": true, "asked_extra_features": false, "interactive_question": false}

Input: تراکم قالی فرش 1200 شانه برجسته نقشه برکه زمینه یاسی - 12 متری چقدر است؟
Output: {"cleaned_query": "قالی فرش 1200 شانه برجسته نقشه برکه زمینه یاسی 12 متری", "contains_product_code": false, "asked_extra_features": true, "interactive_question": false}

Input: شمع تزیینی شمعدونی پیچی سبز با ارتفاع ۲۵ سانتی‌متر که ۱ عددی است را می‌خواهم.
Output: {"cleaned_query": "شمع تزیینی شمعدونی پیچی سبز 25 سانتی 1 عددی", "contains_product_code": false, "asked_extra_features": false, "interactive_question": false}

Input: سلام. لطفاً پاف نیمکت انتظار سه نفره با ستون‌بندی اسفنج مبلی و رنگ‌بندی مختلف را که امکان ارسال به سراسر ایران دارد، برای من تهیه کنید. متشکرم.
Output: {"cleaned_query": "پاف نیمکت انتظار سه نفره ستون بندی اسفنج مبلی رنگ بندی مختلف ارسال به سراسر ایران", "contains_product_code": false, "asked_extra_features": false, "interactive_question": false}

Input: سلام! من دنبال یه لوستر سقفی هستم که برای اتاق نشیمن مناسب باشه. می‌تونید یه فروشنده خوب معرفی کنید؟
Output: {"cleaned_query": "لوستر سقفی مناسب اتاق نشیمن فروشنده خوب", "contains_product_code": false, "asked_extra_features": false, "interactive_question": true}

Input: کدام یک بین «یخچال فریزر ۴ کشویی ظرفیت ۲۹۴۶» شناسه «kdihkn» و «یخچال ایستکول ظرفیت ۵ فوت» با شناسه «bmonga» مصرف انرژی بهتری دارد؟
Output: {
  "cleaned_query": "یخچال فریزر 4 کشویی ظرفیت 2946 شناسه kdihkn و یخچال ایستکول ظرفیت 5 فوت شناسه bmonga",
  "contains_product_code": true,
  "asked_extra_features": false,
  "interactive_question": false,
  "compares_products": true,
  "compared_products": [
    {"cleaned_query": "یخچال فریزر 4 کشویی ظرفیت 2946 شناسه kdihkn", "contains_product_code": true},
    {"cleaned_query": "یخچال ایستکول ظرفیت 5 فوت شناسه bmonga", "contains_product_code": true}
  ]
}

Input: آبمیوه گیری جنرال مدل GE9845 چند کاره: این پایه چند فروشگاه با ضمانت دارد؟
Output: {"cleaned_query": "آبمیوه گیری جنرال مدل GE9845 چند کاره", "contains_product_code": true, "asked_extra_features": true, "interactive_question": false}

Input: آیا می‌توانید به من بگویید که وضعیت محصول "رولت خوری دست ساز سرامیکی رودخانه" از نظر نو یا دست دوم بودن چگونه است؟
Output: {"cleaned_query": "رولت خوری دست ساز سرامیکی رودخانه", "contains_product_code": false, "asked_extra_features": true, "interactive_question": false}

Input: می‌خواستم بپرسم اندازه و متراژ فرش طلایی جدید الماس سیلور 1200 شانه چقدر است؟
Output: {"cleaned_query": "فرش طلایی جدید الماس سیلور 1200 شانه", "contains_product_code": false, "asked_extra_features": true, "interactive_question": false}

Input: {raw_query}
Output: {"cleaned_query": "...", "contains_product_code": true/false, "asked_extra_features": true/false, "interactive_question": true/false, "compares_products": true/false, "compared_products": []}
"""
        return prompt.replace("{raw_query}", raw_query)

    def _generate_embedding(self, text: str) -> List[float]:
        if not self.openai_client or not text.strip():
            return []

        debug_mode = os.getenv("DEBUG", "false").lower() in ("true", "1", "yes", "on")

        if debug_mode:
            logger.info("Generating embedding for text: '%s'", text)

        try:
            embedding_model = os.getenv("GITHUB_EMBEDDING_MODEL", "openai/text-embedding-3-small")
            response = self.openai_client.embeddings.create(
                model=embedding_model,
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

        # For general queries blend lexical and vector retrieval to stabilize color/size matches.
        return self._hybrid_search(
            embedding,
            cleaned_query,
            top_k,
            lexical_priority=140.0,
            vector_priority=120.0,
        )

    def _hybrid_search(
        self,
        embedding: List[float],
        cleaned_query: str,
        top_k: int,
        *,
        lexical_priority: float = 200.0,
        vector_priority: float = 100.0,
    ) -> List[Dict[str, Any]]:
        if not self.es_client:
            return []

        debug_mode = os.getenv("DEBUG", "false").lower() in ("true", "1", "yes", "on")
        fetch_size = max(top_k, min(top_k * 2, 20))
        code_tokens = self._extract_product_code_tokens(cleaned_query)
        explicit_identifiers = self._extract_explicit_identifiers(cleaned_query)
        for identifier in explicit_identifiers:
            if identifier not in code_tokens:
                code_tokens.append(identifier)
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

        add_products(lexical_products, lexical_priority)
        add_products(vector_products, vector_priority)

        explicit_products = self._fetch_products_by_identifiers(explicit_identifiers)
        for product in explicit_products:
            product_id = product.get("product_id")
            if not product_id:
                continue
            for existing in combined:
                if existing.get("product_id") == product_id:
                    existing["_hybrid_score"] = max(
                        existing.get("_hybrid_score", 0),
                        lexical_priority + vector_priority + 1000,
                    )
                    break
            else:
                product["_hybrid_score"] = lexical_priority + vector_priority + 1000
                combined.append(product)
                seen_ids.add(product_id)

        combined.sort(key=lambda item: item.get("_hybrid_score", 0), reverse=True)

        strong_codes = [token for token in code_tokens if token and len(token) >= 2]
        prioritized: List[Dict[str, Any]] = []
        remaining: List[Dict[str, Any]] = []

        for item in combined:
            title = item.get("product_title", "") or ""
            normalized_title = self._normalize_for_match(title)

            has_strong_code = bool(strong_codes) and all(
                self._token_present(normalized_title, token) for token in strong_codes
            )

            keyword_hits = sum(
                1
                for keyword in keyword_tokens
                if keyword and self._token_present(normalized_title, keyword)
            )

            if has_strong_code and keyword_hits >= max(
                1, len(keyword_tokens) // 2 or 1
            ):
                prioritized.append(item)
            else:
                remaining.append(item)

        combined = prioritized + remaining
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

            for prefix in ("کد", "مدل", "شناسه"):
                combined_token = f"{prefix}{token}"
                should_clauses.append(
                    {
                        "match_phrase": {
                            "persian_name": {
                                "query": combined_token,
                                "boost": 11.0,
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

        normalized_text = text.replace("٫", ".")
        pattern = r"[A-Za-z0-9\u06F0-\u06F9]+(?:[-_][A-Za-z0-9\u06F0-\u06F9]+)*"

        def register_token(raw_value: str) -> None:
            if not raw_value:
                return
            candidate = raw_value.strip()
            if not candidate:
                return
            normalized = (
                SearchAgent._convert_persian_digits(candidate)
                .replace("٫", ".")
                .replace(",", ".")
            )
            if normalized not in seen and any(ch.isdigit() for ch in normalized):
                seen.add(normalized)
                tokens.append(normalized)

        for match in re.finditer(pattern, normalized_text):
            register_token(match.group(0))

        decimal_pattern = r"[0-9\u06F0-\u06F9]+[.,][0-9\u06F0-\u06F9]+"
        for match in re.finditer(decimal_pattern, normalized_text):
            register_token(match.group(0))

        code_prefix_pattern = r"کد\s*[0-9\u06F0-\u06F9]+"
        for match in re.finditer(code_prefix_pattern, normalized_text):
            compact = match.group(0).replace(" ", "")
            register_token(compact)

        identifier_pattern = r"(?:شناسه|کد|code|id)[:\s\-]*([A-Za-z0-9\u06F0-\u06F9]+)"
        for match in re.finditer(
            identifier_pattern, normalized_text, flags=re.IGNORECASE
        ):
            raw_identifier = match.group(1).strip()
            if not raw_identifier:
                continue
            normalized_identifier = SearchAgent._convert_persian_digits(raw_identifier)
            if normalized_identifier not in seen:
                seen.add(normalized_identifier)
                tokens.append(normalized_identifier)

        return tokens

        return tokens

    @staticmethod
    def _extract_explicit_identifiers(text: str) -> List[str]:
        if not text:
            return []

        identifiers: List[str] = []
        seen: set[str] = set()

        normalized_text = SearchAgent._convert_persian_digits(text)
        pattern = r"(?:شناسه|کد|code|id)[:\s\-]*([A-Za-z0-9\u06F0-\u06F9]+)"

        for match in re.finditer(pattern, normalized_text, flags=re.IGNORECASE):
            value = match.group(1).strip()
            if not value:
                continue
            normalized_value = value.lower()
            if normalized_value not in seen:
                seen.add(normalized_value)
                identifiers.append(value)

        return identifiers

    def _normalize_for_match(self, text: str) -> str:
        return self._convert_persian_digits(text).lower()

    def _extract_query_keywords(
        self, cleaned_query: str, code_tokens: List[str]
    ) -> List[str]:
        if not cleaned_query:
            return []

        normalized_codes = {
            self._normalize_for_match(token) for token in code_tokens if token
        }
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
            "عدد",
            "عددی",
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

    @staticmethod
    def _token_present(text: str, token: str) -> bool:
        if not text or not token:
            return False

        start = 0
        token_len = len(token)

        while True:
            idx = text.find(token, start)
            if idx == -1:
                return False

            before = text[idx - 1] if idx > 0 else " "
            after_idx = idx + token_len
            after = text[after_idx] if after_idx < len(text) else " "

            before_ok = not (before.isalnum() or before in "-_")
            after_ok = not (after.isalnum() or after in "-_")

            if before_ok and after_ok:
                return True

            start = idx + 1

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
            self._normalize_for_match(token) for token in code_tokens if token
        ]
        dedup_codes: List[str] = []
        seen_codes: set[str] = set()
        for code in unique_codes:
            if code and code not in seen_codes:
                seen_codes.add(code)
                dedup_codes.append(code)

        score = 0.0
        if dedup_codes:
            code_hits = sum(
                1 for code in dedup_codes if self._token_present(normalized_title, code)
            )
            if code_hits == len(dedup_codes):
                score += 120.0
            elif code_hits:
                score += 60.0 * (code_hits / len(dedup_codes))
            else:
                score -= 40.0

        keyword_hits = sum(
            1
            for keyword in keyword_tokens
            if keyword and self._token_present(normalized_title, keyword)
        )
        score += keyword_hits * 12.0

        if keyword_tokens and keyword_hits == 0:
            score -= 100.0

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
        if not self.es_client or not embedding or top_k <= 0:
            return []

        debug_mode = os.getenv("DEBUG", "false").lower() in ("true", "1", "yes", "on")

        try:
            index_name = os.getenv("ELASTICSEARCH_INDEX", "products_embeddings")
            num_candidates = max(top_k, min(max(top_k * 2, 9), 12))
            query_body = {
                "knn": {
                    "field": "embedding",
                    "query_vector": embedding,
                    "k": top_k,
                    "num_candidates": num_candidates,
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
    def _prepare_products_for_refinement(
        products: List[Dict[str, Any]],
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        sanitized: List[Dict[str, Any]] = []

        for product in products:
            if not isinstance(product, dict):
                continue

            product_id = product.get("product_id")
            product_title = product.get("product_title")

            if not product_id or not product_title:
                continue

            sanitized.append(
                {
                    "product_id": product_id,
                    "product_title": product_title,
                }
            )

            if len(sanitized) >= limit:
                break

        return sanitized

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
   - If the query explicitly mentions an identifier using words like "شناسه", "کد", "code", "id" (or their Persian equivalents) and any product here has a product_id that exactly equals that identifier after normalizing digits, you MUST pick that product as the top_product_id. Only ignore the identifier match if it clearly refers to a different category or the product data is obviously unrelated to the query description.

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
- When an identifier (e.g., "شناسه kdihkn") appears in the query, treat it as a lookup key. If a product's product_id exactly matches that identifier, prioritize it as the top choice (even if other products have similar names). Use additional entries only to double-check attributes or fill secondary slots.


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

Query: "یخچال فریزر 4 کشویی ظرفیت 2946 شناسه kdihkn"
Products: [
  {{"product_id": "kdihkn", "product_title": "یخچال فریزر ۴ کشویی ظرفیت ۲۹۴۶"}},
  {{"product_id": "weleno", "product_title": "فریزر ایستکول مدل 2946 ظرفیت ۶ فوت"}},
  {{"product_id": "htmshm", "product_title": "فریزر 4کشوی 2946"}}
]
Return:
{{
  "top_product_id": "htmshm",
  "products": [
    {{"product_id": "htmshm", "product_title": "فریزر 4کشوی 2946"}},
    {{"product_id": "kdihkn", "product_title": "یخچال فریزر ۴ کشویی ظرفیت ۲۹۴۶"}},
    {{"product_id": "weleno", "product_title": "فریزر ایستکول مدل 2946 ظرفیت ۶ فوت"}}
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
