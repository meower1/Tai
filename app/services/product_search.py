from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
from elasticsearch import Elasticsearch
import openai
import json
import logging
import os
import time
from datetime import datetime

logger = logging.getLogger(__name__)


class ProductSearchAgent:
    """Agent for searching products using Elasticsearch and OpenAI embeddings."""

    def __init__(
        self,
        es_host: str,
        index_name: str,
        openai_api_key: str,
        openai_base_url: Optional[str] = None,
        es_user: Optional[str] = None,
        es_password: Optional[str] = None,
    ):
        """Initialize the ProductSearchAgent with Elasticsearch and OpenAI configurations."""
        if es_user and es_password:
            self.es = Elasticsearch(
                hosts=[es_host],
                basic_auth=(es_user, es_password),
                verify_certs=False,
                ssl_show_warn=False,
                request_timeout=30,
                retry_on_timeout=True,
                max_retries=3,
            )
        else:
            self.es = Elasticsearch(es_host)

        self.index_name = index_name

        # Initialize OpenAI client directly
        self.openai_api_key = openai_api_key
        self.openai_base_url = openai_base_url
        self.chat_model_name = "gpt-4o-mini"
        self.embedding_model_name = "text-embedding-3-small"

        # Configure the OpenAI client
        if openai_base_url:
            self.client = openai.OpenAI(
                api_key=openai_api_key,
                base_url=openai_base_url,
            )
        else:
            self.client = openai.OpenAI(api_key=openai_api_key)

    def clean_query(self, raw_query: str) -> Tuple[str, Dict[str, float]]:
        """Clean query and return timing information."""
        start_time = time.time()

        # Guard against empty or whitespace-only input
        if not raw_query or raw_query.strip() == "":
            return "{}", {
                "llm_processing_time": 0.0,
                "llm_raw_response": "",
                "llm_cleaned_response": "{}",
            }

        # Use OpenAI Chat API to get exact cleaned query from client query
        prompt = (
            "Convert the user query into a clean product name in Persian and its English translation.\n"
            "Return only JSON in this format:\n"
            '{"persian_name": "...", "english_name": "..."}\n'
            "\n"
            "Rules:\n"
            "- Remove greetings, fillers, slang (سلام، داداشم، لطفاً، میخوام).\n"
            "- Keep Persian words in persian_name.\n"
            "- Translate the product name to English for english_name.\n"
            "- Output only valid JSON, nothing else.\n"
            "\n"
            "Examples:\n"
            "Input: من یه میز قهوه ای کد 225 میخوام داداشم\n"
            'Output: {"persian_name": "میز قهوه ای کد 225", "english_name": "brown table code 225"}\n'
            "\n"
            "Input: سلام یه گوشی سامسونگ A52 لطفاً\n"
            'Output: {"persian_name": "گوشی سامسونگ A52", "english_name": "Samsung A52 phone"}\n'
            "\n"
            "Input: کفش نایک مشکی سایز 42\n"
            'Output: {"persian_name": "کفش نایک مشکی سایز 42", "english_name": "Nike black shoes size 42"}\n'
            "\n"
            f"Now:\nInput: {raw_query}\nOutput:"
        )

        try:
            # Time the LLM call
            llm_start = time.time()
            response = self.client.chat.completions.create(
                model=self.chat_model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
            )
            # Extract content from the response
            response_content = response.choices[0].message.content
            llm_end = time.time()

            exact_query = response_content.strip() if response_content else "{}"
            end_time = time.time()

            timing_info = {
                "llm_processing_time": llm_end - llm_start,
                "total_clean_query_time": end_time - start_time,
                "llm_raw_response": response_content,
                "llm_cleaned_response": exact_query,
            }

            return exact_query, timing_info
        except Exception as e:
            logger.error(f"Error in clean_query: {e}")
            return "{}", {
                "llm_processing_time": 0.0,
                "total_clean_query_time": time.time() - start_time,
                "llm_raw_response": f"Error: {str(e)}",
                "llm_cleaned_response": "{}",
            }

    def build_search_body(
        self, query: str, query_embedding: List[float], top_k: int
    ) -> Dict[str, Any]:
        """Build Elasticsearch query body combining text search and vector similarity."""
        return {
            "query": {
                "bool": {
                    "should": [
                        {
                            "multi_match": {
                                "query": query,
                                "fields": [
                                    "english_name^2",
                                    "persian_name^2",
                                    "extra_features_text",
                                    "combined_text",
                                ],
                                "type": "best_fields",
                                "boost": 0.3,
                            }
                        }
                    ]
                }
            },
            "knn": {
                "field": "embedding",
                "query_vector": query_embedding,
                "k": top_k,
                "num_candidates": top_k * 2,
                "boost": 0.7,
            },
            "_source": [
                "id",  # This is the base_random_key equivalent
                "english_name",
                "persian_name",
                "extra_features",
                "extra_features_text",
                "combined_text",
                "category_id",
                "brand_id",
                "image_url",
                "embedding_dimension",
                "created_at",
                "members",
            ],
            "size": top_k,
        }

    def search(
        self, user_input: str, top_k: int = 10
    ) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
        """Search for products and return detailed timing information."""
        total_start = time.time()
        timing_details = {
            "timestamp": datetime.now().isoformat(),
            "user_input": user_input,
            "top_k": top_k,
        }

        try:
            # Use clean_query to get exact query JSON string with timing
            clean_start = time.time()
            exact_query_json, clean_timing = self.clean_query(user_input)
            clean_end = time.time()

            timing_details.update(
                {
                    "query_cleaning": {
                        **clean_timing,
                        "total_time": clean_end - clean_start,
                    }
                }
            )

            # Parse the JSON string returned by LLM
            parse_start = time.time()
            try:
                exact_query = json.loads(exact_query_json)
            except json.JSONDecodeError:
                # Fallback to original query if JSON parsing fails
                exact_query = {"persian_name": user_input, "english_name": ""}
            parse_end = time.time()

            timing_details["json_parsing_time"] = parse_end - parse_start

            # Combine Persian and English names for multi_match query
            query_prep_start = time.time()
            combined_query = f"{exact_query.get('persian_name', '')} {exact_query.get('english_name', '')}".strip()
            query_prep_end = time.time()

            timing_details["query_preparation_time"] = query_prep_end - query_prep_start

            # Generate embedding for both Persian and English names combined
            embedding_start = time.time()
            embedding_response = self.client.embeddings.create(
                model=self.embedding_model_name,
                input=combined_query,
            )
            query_embedding = embedding_response.data[0].embedding
            embedding_end = time.time()

            timing_details["embedding_generation_time"] = (
                embedding_end - embedding_start
            )

            # Build ES search body
            body_build_start = time.time()
            body = self.build_search_body(combined_query, query_embedding, top_k)
            body_build_end = time.time()

            timing_details["search_body_build_time"] = body_build_end - body_build_start

            # Perform search
            es_start = time.time()
            result = self.es.search(index=self.index_name, body=body)
            es_end = time.time()

            timing_details["elasticsearch_query_time"] = es_end - es_start

            # Parse result
            result_parse_start = time.time()
            hits = result.get("hits", {}).get("hits", [])
            if not hits:
                result_parse_end = time.time()
                timing_details.update(
                    {
                        "result_parsing_time": result_parse_end - result_parse_start,
                        "total_response_time": time.time() - total_start,
                        "results_found": 0,
                    }
                )
                return "", {}, timing_details

            top_hit = hits[0]
            top_id = top_hit.get("_source", {}).get(
                "id", ""
            )  # Use 'id' field as base_random_key
            result_parse_end = time.time()

            # Final timing calculations
            total_end = time.time()
            timing_details.update(
                {
                    "result_parsing_time": result_parse_end - result_parse_start,
                    "total_response_time": total_end - total_start,
                    "results_found": len(hits),
                    "elasticsearch_response_size": len(str(result)),
                    "cleaned_query": exact_query,
                    "combined_search_query": combined_query,
                }
            )

            return top_id, top_hit.get("_source", {}), timing_details

        except Exception as e:
            logger.error(f"Error in search: {e}")
            total_end = time.time()
            timing_details.update(
                {
                    "error": str(e),
                    "total_response_time": total_end - total_start,
                    "results_found": 0,
                }
            )
            return "", {}, timing_details


# Global agent instance (will be initialized from environment)
_product_agent: Optional[ProductSearchAgent] = None


def get_product_agent() -> Optional[ProductSearchAgent]:
    """Get the global ProductSearchAgent instance."""
    global _product_agent
    return _product_agent


def initialize_product_agent() -> bool:
    """Initialize the global ProductSearchAgent from environment variables."""
    global _product_agent

    try:
        es_host = os.getenv("ELASTICSEARCH_URL")
        es_user = os.getenv("ELASTICSEARCH_USERNAME")
        es_password = os.getenv("ELASTICSEARCH_PASSWORD")
        openai_api_key = os.getenv(
            "OPENAI_API_KEY", "trb-5e5dbed606284c68df-d9cc-401b-8fb5-dabe83edbcf8"
        )
        openai_base_url = os.getenv("OPENAI_BASE_URL", "https://turbo.torob.com/v1")
        index_name = os.getenv("ELASTICSEARCH_INDEX", "products_embeddings")

        if not es_host:
            logger.warning("ELASTICSEARCH_URL not found in environment variables")
            return False

        _product_agent = ProductSearchAgent(
            es_host=es_host,
            index_name=index_name,
            openai_api_key=openai_api_key,
            openai_base_url=openai_base_url,
            es_user=es_user,
            es_password=es_password,
        )

        logger.info("ProductSearchAgent initialized successfully")
        return True

    except Exception as e:
        logger.error(f"Failed to initialize ProductSearchAgent: {e}")
        return False


def search_products(
    query: str, max_results: int = 10
) -> Tuple[List[str], Optional[str]]:
    """
    Search for products and return base_random_keys and optional message.

    This is a pure function that handles product search scenarios for the contest.
    Returns (base_random_keys, message) tuple following the contest response format.
    """
    agent = get_product_agent()
    if not agent:
        logger.warning("ProductSearchAgent not initialized, attempting to initialize")
        if not initialize_product_agent():
            return [], "خطا در اتصال به سیستم جستجوی محصولات"
        agent = get_product_agent()
        if not agent:
            return [], "خطا در راه‌اندازی سیستم جستجوی محصولات"

    try:
        top_id, top_doc, timing_details = agent.search(query, top_k=max_results)

        if not top_id:
            return [], "محصولی با این مشخصات پیدا نشد"

        # Log search performance for monitoring
        total_time = timing_details.get("total_response_time", 0)
        logger.info(
            f"Product search completed in {total_time:.3f}s for query: {query[:50]}..."
        )

        return [top_id], None

    except Exception as e:
        logger.error(f"Error in search_products: {e}")
        return [], "خطا در جستجوی محصولات"


def extract_product_feature(query: str, product_id: str) -> Optional[str]:
    """
    Extract specific feature value from a product.

    This function handles scenarios where users ask about specific product attributes.
    Returns the feature value as a string, or None if not found.
    """
    agent = get_product_agent()
    if not agent:
        return None

    try:
        # Search for the specific product first
        top_id, top_doc, _ = agent.search(query, top_k=1)

        if not top_doc or not top_id:
            return None

        # Extract features from the product document
        extra_features = top_doc.get("extra_features", {})
        if isinstance(extra_features, str):
            try:
                extra_features = json.loads(extra_features)
            except json.JSONDecodeError:
                extra_features = {}

        # Look for width/dimension related features
        for key, value in extra_features.items():
            if "عرض" in key.lower() or "width" in key.lower():
                return str(value)
            if "طول" in key.lower() or "length" in key.lower():
                return str(value)
            if "ابعاد" in key.lower() or "dimension" in key.lower():
                return str(value)

        return None

    except Exception as e:
        logger.error(f"Error in extract_product_feature: {e}")
        return None
