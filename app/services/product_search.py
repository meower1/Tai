from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
from elasticsearch import Elasticsearch
import openai
import json
import logging
import os

logger = logging.getLogger(__name__)

_es_client: Optional[Elasticsearch] = None
_openai_client: Optional[openai.OpenAI] = None
_index_name: str = "products_embeddings"

PERSIAN_TO_ENGLISH_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")


def convert_persian_numbers(text: str) -> str:
    return text.translate(PERSIAN_TO_ENGLISH_DIGITS)


def get_elasticsearch_client() -> Optional[Elasticsearch]:
    global _es_client
    if _es_client is None:
        es_host = os.getenv("ELASTICSEARCH_URL")
        es_user = os.getenv("ELASTICSEARCH_USERNAME")
        es_password = os.getenv("ELASTICSEARCH_PASSWORD")

        if not es_host:
            return None

        if es_user and es_password:
            _es_client = Elasticsearch(
                hosts=[es_host],
                basic_auth=(es_user, es_password),
                verify_certs=False,
                ssl_show_warn=False,
                request_timeout=30,
                retry_on_timeout=True,
                max_retries=3,
            )
        else:
            _es_client = Elasticsearch(es_host)
    return _es_client


def get_openai_client() -> Optional[openai.OpenAI]:
    global _openai_client
    if _openai_client is None:
        api_key = os.getenv(
            "OPENAI_API_KEY", "trb-5e5dbed606284c68df-d9cc-401b-8fb5-dabe83edbcf8"
        )
        base_url = os.getenv("OPENAI_BASE_URL", "https://turbo.torob.com/v1")

        if base_url:
            _openai_client = openai.OpenAI(api_key=api_key, base_url=base_url)
        else:
            _openai_client = openai.OpenAI(api_key=api_key)
    return _openai_client


def clean_persian_query(raw_query: str) -> str:
    if not raw_query or not raw_query.strip():
        return ""

    prompt = (
        "Clean the Persian product query by removing greetings, fillers, and slang words.\n"
        "Convert any Persian digits (۰۱۲۳۴۵۶۷۸۹) to English digits (0123456789).\n"
        "Return only the cleaned Persian product name, nothing else.\n\n"
        "Rules:\n"
        "- Remove: سلام، داداشم، لطفاً، میخوام، ممنون، تشکر\n"
        "- Keep product codes, brands, colors, sizes\n"
        "- Convert Persian numbers to English\n"
        "- Output only the cleaned text\n\n"
        "Examples:\n"
        "Input: سلام من یه میز قهوه ای کد ۲۲۵ میخوام داداشم\n"
        "Output: میز قهوه ای کد 225\n\n"
        "Input: لطفاً گوشی سامسونگ A۵۲ برام پیدا کن\n"
        "Output: گوشی سامسونگ A52\n\n"
        f"Input: {raw_query}\n"
        "Output:"
    )

    client = get_openai_client()
    if not client:
        return convert_persian_numbers(raw_query.strip())

    try:
        response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )

        cleaned_query = (
            response.choices[0].message.content.strip()
            if response.choices[0].message.content
            else ""
        )
        return convert_persian_numbers(cleaned_query)

    except Exception as e:
        logger.error(f"Error cleaning query: {e}")
        return convert_persian_numbers(raw_query.strip())


def generate_embedding(text: str) -> List[float]:
    client = get_openai_client()
    if not client:
        return []

    try:
        response = client.embeddings.create(
            model="text-embedding-3-small",
            input=text,
        )
        return response.data[0].embedding

    except Exception as e:
        logger.error(f"Error generating embedding: {e}")
        return []


def build_vector_search_query(embedding: List[float], top_k: int) -> Dict[str, Any]:
    return {
        "knn": {
            "field": "embedding",
            "query_vector": embedding,
            "k": top_k,
            "num_candidates": top_k * 3,
        },
        "_source": {"excludes": ["embedding"]},
        "size": top_k,
    }


def search_products_by_vector(
    query_embedding: List[float], top_k: int = 10
) -> List[Dict[str, Any]]:
    es_client = get_elasticsearch_client()
    if not es_client:
        return []

    try:
        global _index_name
        index_name = os.getenv("ELASTICSEARCH_INDEX", _index_name)

        query_body = build_vector_search_query(query_embedding, top_k)
        result = es_client.search(index=index_name, body=query_body)

        hits = result.get("hits", {}).get("hits", [])
        return [hit["_source"] for hit in hits]

    except Exception as e:
        logger.error(f"Error searching products: {e}")
        return []


def search(user_input: str, top_k: int = 10) -> Tuple[str, Dict[str, Any], str]:
    try:
        cleaned_query = clean_persian_query(user_input)

        if not cleaned_query:
            return "", {}, ""

        query_embedding = generate_embedding(cleaned_query)

        if not query_embedding:
            return "", {}, cleaned_query

        products = search_products_by_vector(query_embedding, top_k)

        if not products:
            return "", {}, cleaned_query

        top_product = products[0]
        top_id = top_product.get("id", "")

        return top_id, top_product, cleaned_query

    except Exception as e:
        logger.error(f"Error in search: {e}")
        return "", {}, ""


def initialize_search_system() -> bool:
    try:
        es_client = get_elasticsearch_client()
        openai_client = get_openai_client()

        if not es_client:
            logger.warning("Failed to initialize Elasticsearch client")
            return False

        if not openai_client:
            logger.warning("Failed to initialize OpenAI client")
            return False

        logger.info("Product search system initialized successfully")
        return True

    except Exception as e:
        logger.error(f"Failed to initialize search system: {e}")
        return False


def search_products(
    query: str, max_results: int = 10
) -> Tuple[List[str], Optional[str]]:
    if not initialize_search_system():
        return [], "خطا در اتصال به سیستم جستجوی محصولات"

    try:
        top_id, top_product, cleaned_query = search(query, top_k=max_results)

        if not top_id:
            return [], "محصولی با این مشخصات پیدا نشد"

        logger.info(f"Product search completed for query: {query[:50]}...")
        return [top_id], None

    except Exception as e:
        logger.error(f"Error in search_products: {e}")
        return [], "خطا در جستجوی محصولات"


def extract_product_feature(query: str, product_id: str = "") -> Optional[str]:
    if not initialize_search_system():
        return None

    try:
        top_id, top_product, cleaned_query = search(query, top_k=1)

        if not top_product or not top_id:
            return None

        extra_features = top_product.get("extra_features", {})
        if isinstance(extra_features, str):
            try:
                extra_features = json.loads(extra_features)
            except json.JSONDecodeError:
                extra_features = {}

        for key, value in extra_features.items():
            if any(
                term in key.lower()
                for term in ["عرض", "width", "طول", "length", "ابعاد", "dimension"]
            ):
                return str(value)

        return None

    except Exception as e:
        logger.error(f"Error in extract_product_feature: {e}")
        return None
