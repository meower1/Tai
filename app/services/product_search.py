from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
from elasticsearch import Elasticsearch
import openai
import json
import logging
import os
import re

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


def clean_persian_query(raw_query: str) -> Tuple[str, bool]:
    """Clean query and detect if it contains product models/codes."""
    logger.debug(f"[DEBUG] clean_persian_query input: '{raw_query}'")

    if not raw_query or not raw_query.strip():
        logger.debug("[DEBUG] Empty query, returning empty string")
        return "", False

    prompt = (
        "Clean the Persian product query by removing greetings, fillers, formal request phrases, and slang words.\n"
        "Convert any Persian digits (۰۱۲۳۴۵۶۷۸۹) to English digits (0123456789).\n"
        "Also detect if the query contains product models, codes, or specific identifiers.\n"
        "Return response in JSON format only:\n\n"
        "{\n"
        '  "cleaned_query": "cleaned Persian product name",\n'
        '  "contains_model": true/false\n'
        "}\n\n"
        "Rules:\n"
        "- Remove: سلام، داداشم، لطفاً، میخوام، ممنون، تشکر، درخواست، محصول، درخواست محصول\n"
        "- Keep product codes, brands, colors, sizes, specific product attributes\n"
        "- Convert Persian numbers to English\n"
        "- Set contains_model=true if query has: مدل، کد، model, code, specific alphanumeric identifiers\n\n"
        "Examples:\n"
        "Input: سلام من یه میز قهوه ای کد ۲۲۵ میخوام داداشم\n"
        'Output: {"cleaned_query": "میز قهوه ای کد 225", "contains_model": true}\n\n'
        "Input: لطفاً گوشی سامسونگ A۵۲ برام پیدا کن\n"
        'Output: {"cleaned_query": "گوشی سامسونگ A52", "contains_model": true}\n\n'
        "Input: درخواست محصول فلاور بگ شامل رز سفید، آفتابگردان، عروس و ورونیکا\n"
        'Output: {"cleaned_query": "فلاور بگ شامل رز سفید، آفتابگردان، عروس و ورونیکا", "contains_model": false}\n\n'
        "Input: یه کفش آدیداس مشکی میخوام\n"
        'Output: {"cleaned_query": "کفش آدیداس مشکی", "contains_model": false}\n\n'
        f"Input: {raw_query}\n"
        "Output:"
    )

    logger.debug(f"[DEBUG] LLM prompt prepared, length: {len(prompt)} chars")

    client = get_openai_client()
    if not client:
        # Fallback: simple regex-based detection
        cleaned = convert_persian_numbers(raw_query.strip())
        has_model = bool(
            re.search(
                r"(?:مدل|کد|model|code)\s*[A-Za-z0-9]+|[A-Za-z]\d{2,}",
                cleaned,
                re.IGNORECASE,
            )
        )
        logger.debug(
            f"[DEBUG] No OpenAI client, fallback - cleaned: '{cleaned}', has_model: {has_model}"
        )
        return cleaned, has_model

    try:
        logger.debug("[DEBUG] Sending request to OpenAI chat completion...")
        response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        logger.debug("[DEBUG] OpenAI response received")

        response_text = (
            response.choices[0].message.content.strip()
            if response.choices[0].message.content
            else ""
        )
        logger.debug(f"[DEBUG] LLM raw response: '{response_text}'")
        logger.debug(f"[DEBUG] LLM response length: {len(response_text)} chars")

        # Parse JSON response
        try:
            logger.debug("[DEBUG] Attempting to parse JSON response...")
            result = json.loads(response_text)
            logger.debug(f"[DEBUG] JSON parsed successfully: {result}")

            cleaned_query = convert_persian_numbers(result.get("cleaned_query", ""))
            contains_model = bool(result.get("contains_model", False))

            logger.debug(
                f"[DEBUG] After conversion - cleaned: '{cleaned_query}', contains_model: {contains_model}"
            )
            logger.debug(f"[DEBUG] Original vs cleaned query comparison:")
            logger.debug(f"[DEBUG]   Original: '{raw_query}'")
            logger.debug(f"[DEBUG]   Cleaned:  '{cleaned_query}'")
            logger.debug(f"[DEBUG]   Changed:  {raw_query.strip() != cleaned_query}")

            return cleaned_query, contains_model
        except json.JSONDecodeError as je:
            # Fallback if JSON parsing fails
            logger.warning(f"[DEBUG] JSON parsing failed: {je}")
            logger.warning(f"[DEBUG] Problematic JSON: '{response_text}'")
            cleaned = convert_persian_numbers(response_text or raw_query.strip())
            has_model = bool(
                re.search(
                    r"(?:مدل|کد|model|code)\s*[A-Za-z0-9]+|[A-Za-z]\d{2,}",
                    cleaned,
                    re.IGNORECASE,
                )
            )
            logger.debug(
                f"[DEBUG] Fallback after JSON error - cleaned: '{cleaned}', has_model: {has_model}"
            )
            return cleaned, has_model

    except Exception as e:
        logger.error(f"[DEBUG] Error cleaning query: {e}")
        cleaned = convert_persian_numbers(raw_query.strip())
        has_model = bool(
            re.search(
                r"(?:مدل|کد|model|code)\s*[A-Za-z0-9]+|[A-Za-z]\d{2,}",
                cleaned,
                re.IGNORECASE,
            )
        )
        logger.debug(
            f"[DEBUG] Exception fallback - cleaned: '{cleaned}', has_model: {has_model}"
        )
        return cleaned, has_model


def extract_product_codes(text: str) -> List[str]:
    """Extract product codes/models from text using regex patterns."""
    logger.debug(f"[DEBUG] extract_product_codes input: '{text}'")

    if not text:
        logger.debug("[DEBUG] Empty text, returning empty list")
        return []

    # Convert Persian numbers first
    text = convert_persian_numbers(text)
    logger.debug(f"[DEBUG] After Persian number conversion: '{text}'")

    patterns = [
        r"(?:مدل|مدر|model)\s*([A-Za-z0-9]+)",  # مدل G0231
        r"(?:کد|کود|code)\s*([A-Za-z0-9]+)",  # کد D14
        r"\b([A-Za-z]\d{2,})\b",  # G0231, A52, D14
        r"\b([A-Za-z]{2,}\d+)\b",  # iPhone12, Samsung123
    ]

    codes = []
    for i, pattern in enumerate(patterns):
        matches = re.findall(pattern, text, re.IGNORECASE)
        logger.debug(f"[DEBUG] Pattern {i+1} ('{pattern}') found: {matches}")
        codes.extend(matches)

    # Remove duplicates and filter short codes
    filtered_codes = list(dict.fromkeys([code for code in codes if len(code) >= 2]))
    logger.debug(f"[DEBUG] Final extracted codes: {filtered_codes}")
    return filtered_codes


def evaluate_model_match(
    products: List[Dict[str, Any]], user_codes: List[str]
) -> Optional[Dict[str, Any]]:
    """Evaluate vector search results to find exact model/code matches."""
    logger.debug(
        f"[DEBUG] evaluate_model_match - user_codes: {user_codes}, num_products: {len(products)}"
    )

    if not products or not user_codes:
        logger.debug("[DEBUG] No products or no user codes, returning None")
        return None

    # Check each product for exact code matches
    for i, product in enumerate(products):
        product_id = product.get("id", "unknown")
        logger.debug(f"[DEBUG] Checking product {i+1}/{len(products)}: {product_id}")

        product_text = ""

        # Combine relevant text fields
        for field in [
            "persian_name",
            "english_name",
            "extra_features_text",
            "combined_text",
        ]:
            value = product.get(field, "")
            if value:
                product_text += f" {value}"

        logger.debug(
            f"[DEBUG] Product {product_id} combined text: '{product_text[:100]}...'"
        )

        # Extract codes from product text
        product_codes = extract_product_codes(product_text)
        logger.debug(f"[DEBUG] Product {product_id} extracted codes: {product_codes}")

        # Check for exact matches
        for user_code in user_codes:
            for prod_code in product_codes:
                if user_code.upper() == prod_code.upper():
                    logger.info(
                        f"[DEBUG] ✅ EXACT MATCH FOUND: user code '{user_code}' matches product code '{prod_code}' in product {product_id}"
                    )
                    return product
                else:
                    logger.debug(f"[DEBUG] No match: '{user_code}' != '{prod_code}'")

    # No exact match found, return None (will fallback to first vector result)
    logger.debug("[DEBUG] ❌ No exact model match found, returning None for fallback")
    return None


def generate_embedding(text: str) -> List[float]:
    logger.debug(f"[DEBUG] generate_embedding input: '{text}'")
    logger.debug(f"[DEBUG] Input text length: {len(text)} chars")

    client = get_openai_client()
    if not client:
        logger.debug("[DEBUG] No OpenAI client available for embedding")
        return []

    try:
        logger.debug("[DEBUG] Sending request to OpenAI embeddings...")
        response = client.embeddings.create(
            model="text-embedding-3-small",
            input=text,
        )
        logger.debug("[DEBUG] OpenAI embeddings response received")

        embedding = response.data[0].embedding
        logger.debug(f"[DEBUG] Generated embedding length: {len(embedding)}")
        logger.debug(f"[DEBUG] Embedding sample (first 5): {embedding[:5]}")
        return embedding

    except Exception as e:
        logger.error(f"[DEBUG] Error generating embedding: {e}")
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
        logger.debug("[DEBUG] No Elasticsearch client available")
        return []

    try:
        global _index_name
        index_name = os.getenv("ELASTICSEARCH_INDEX", _index_name)
        logger.debug(f"[DEBUG] Using Elasticsearch index: {index_name}")

        query_body = build_vector_search_query(query_embedding, top_k)
        logger.debug(
            f"[DEBUG] Elasticsearch query body prepared, requesting top {top_k} results"
        )

        result = es_client.search(index=index_name, body=query_body)
        logger.debug("[DEBUG] Elasticsearch search completed")

        hits = result.get("hits", {}).get("hits", [])
        logger.debug(f"[DEBUG] Elasticsearch returned {len(hits)} hits")

        # Log detailed information about all results
        products = []
        for i, hit in enumerate(hits):
            source = hit["_source"]
            score = hit.get("_score", 0)
            product_id = source.get("id", "unknown")
            persian_name = source.get("persian_name", "N/A")

            logger.debug(
                f"[DEBUG] Result {i+1}/{len(hits)}: score={score:.6f}, id={product_id}, name='{persian_name}'"
            )

            # Check if this is the expected product
            if product_id == "qamhdc":
                logger.debug(
                    f"[DEBUG] *** FOUND EXPECTED PRODUCT 'qamhdc' at position {i+1} with score {score:.6f} ***"
                )

            products.append(source)

        # Special check: Is qamhdc in the results at all?
        qamhdc_found = any(p.get("id") == "qamhdc" for p in products)
        if not qamhdc_found:
            logger.debug(
                "[DEBUG] *** WARNING: Expected product 'qamhdc' NOT FOUND in top results ***"
            )
        else:
            qamhdc_position = next(
                (i + 1 for i, p in enumerate(products) if p.get("id") == "qamhdc"), None
            )
            logger.debug(
                f"[DEBUG] Expected product 'qamhdc' found at position {qamhdc_position}"
            )

        return products

    except Exception as e:
        logger.error(f"[DEBUG] Error searching products: {e}")
        return []


def search(user_input: str, top_k: int = 10) -> Tuple[str, Dict[str, Any], str]:
    try:
        logger.debug(f"[DEBUG] ========== SEARCH START ==========")
        logger.debug(f"[DEBUG] User input: '{user_input}'")
        logger.debug(f"[DEBUG] top_k: {top_k}")

        # Get cleaned query and model detection flag
        cleaned_query, contains_model = clean_persian_query(user_input)
        logger.debug(
            f"[DEBUG] After cleaning - query: '{cleaned_query}', contains_model: {contains_model}"
        )

        if not cleaned_query:
            logger.debug("[DEBUG] Empty cleaned query, returning empty result")
            return "", {}, ""

        query_embedding = generate_embedding(cleaned_query)
        logger.debug(
            f"[DEBUG] Generated embedding length: {len(query_embedding) if query_embedding else 0}"
        )

        if not query_embedding:
            logger.debug("[DEBUG] No embedding generated, returning empty result")
            return "", {}, cleaned_query

        # Get more results if we need to evaluate for model matches
        search_k = max(top_k, 5) if contains_model else top_k
        logger.debug(
            f"[DEBUG] Searching with k={search_k} (contains_model={contains_model})"
        )

        products = search_products_by_vector(query_embedding, search_k)
        logger.debug(f"[DEBUG] Vector search returned {len(products)} products")

        if not products:
            logger.debug("[DEBUG] No products found, returning empty result")
            return "", {}, cleaned_query

        # Log top few products for debugging
        for i, product in enumerate(products[:3]):
            product_id = product.get("id", "unknown")
            persian_name = product.get("persian_name", "N/A")
            logger.debug(f"[DEBUG] Product {i+1}: {product_id} - '{persian_name}'")

        # If query contains model codes, try to find exact match
        if contains_model:
            logger.debug(
                "[DEBUG] 🔍 Model detected, extracting codes from cleaned query..."
            )
            user_codes = extract_product_codes(cleaned_query)
            logger.debug(f"[DEBUG] User codes extracted: {user_codes}")

            if user_codes:
                logger.debug(
                    "[DEBUG] 🔍 Evaluating products for exact model matches..."
                )
                exact_match = evaluate_model_match(products, user_codes)
                if exact_match:
                    top_product = exact_match
                    top_id = exact_match.get("id", "")
                    logger.info(
                        f"[DEBUG] ✅ Model-aware search found exact match: {top_id} for codes: {user_codes}"
                    )
                else:
                    # No exact match, fall back to first vector result
                    top_product = products[0]
                    top_id = top_product.get("id", "")
                    logger.info(
                        f"[DEBUG] ⚠️  Model-aware search fell back to vector result: {top_id}"
                    )
            else:
                # Model detected but no codes extracted, use vector result
                top_product = products[0]
                top_id = top_product.get("id", "")
                logger.debug(
                    f"[DEBUG] 🤷 Model detected but no codes extracted, using vector result: {top_id}"
                )
        else:
            # No model detected, use regular vector search result
            top_product = products[0]
            top_id = top_product.get("id", "")
            logger.debug(
                f"[DEBUG] 📊 No model detected, using regular vector result: {top_id}"
            )

        logger.debug(f"[DEBUG] ========== SEARCH END ==========")
        logger.debug(f"[DEBUG] Final result: {top_id}")
        return top_id, top_product, cleaned_query

    except Exception as e:
        logger.error(f"[DEBUG] ❌ Error in search: {e}")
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
    #
    try:
        top_id, top_product, cleaned_query = search(query, top_k=max_results)

        if not top_id:
            return [], "محصولی با این مشخصات پیدا نشد"

        logger.info(f"Product search completed for query: {query[:50]}...")
        return [top_id], None

    except Exception as e:
        logger.error(f"Error in search_products: {e}")
        return [], "خطا در جستجوی محصولات"


def fetch_members_data(base_random_key: str) -> List[Dict[str, Any]]:
    """Fetch members (shop pricing data) for a given base product from Elasticsearch."""
    logger.debug(f"[DEBUG] fetch_members_data for base_random_key: {base_random_key}")

    es_client = get_elasticsearch_client()
    if not es_client:
        logger.debug("[DEBUG] No Elasticsearch client available for members data")
        return []

    try:
        members_index = os.getenv("ELASTICSEARCH_MEMBERS_INDEX", "members")
        logger.debug(f"[DEBUG] Using members index: {members_index}")

        # Query members index for this base product
        query_body = {
            "query": {"term": {"base_random_key": base_random_key}},
            "size": 100,  # Limit to top 100 shops
            "sort": [{"price": {"order": "asc"}}],  # Sort by price ascending
        }

        result = es_client.search(index=members_index, body=query_body)
        hits = result.get("hits", {}).get("hits", [])

        logger.debug(
            f"[DEBUG] Elasticsearch query for base_random_key '{base_random_key}' returned {len(hits)} hits"
        )
        logger.debug(
            f"[DEBUG] Total hits available: {result.get('hits', {}).get('total', {})}"
        )

        members_data = []
        for hit in hits:
            source = hit.get("_source", {})
            members_data.append(
                {
                    "random_key": source.get("random_key", ""),
                    "shop_id": source.get("shop_id", "Unknown"),
                    "price": source.get("price", 0),
                    "availability": source.get("availability", "unknown"),
                }
            )

        logger.debug(f"[DEBUG] Found {len(members_data)} members for {base_random_key}")
        if members_data:
            prices = [m.get("price", 0) for m in members_data if m.get("price", 0) > 0]
            logger.debug(
                f"[DEBUG] Price range: min={min(prices) if prices else 0}, max={max(prices) if prices else 0}"
            )

        return members_data

    except Exception as e:
        logger.error(f"[DEBUG] Error fetching members data: {e}")
        return []


def get_product_with_members(
    product_id: str,
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    """Get full product details with members data."""
    logger.debug(f"[DEBUG] get_product_with_members for product_id: {product_id}")

    es_client = get_elasticsearch_client()
    if not es_client:
        return None, []

    try:
        # Get product details
        index_name = os.getenv("ELASTICSEARCH_INDEX", "products_embeddings")
        product_result = es_client.get(index=index_name, id=product_id)
        product_data = product_result.get("_source", {})

        # Add the ID to the product data
        product_data["id"] = product_id

        # Get members data
        members_data = fetch_members_data(product_id)

        logger.debug(f"[DEBUG] Retrieved product with {len(members_data)} members")
        return product_data, members_data

    except Exception as e:
        logger.error(f"[DEBUG] Error getting product with members: {e}")
        return None, []


def fetch_shops_data(shop_ids: List[str]) -> List[Dict[str, Any]]:
    """Fetch shop details including warranty and city information from Elasticsearch."""
    logger.debug(
        f"[DEBUG] fetch_shops_data for {len(shop_ids)} shop IDs: {shop_ids[:5]}..."
    )

    es_client = get_elasticsearch_client()
    if not es_client:
        logger.debug("[DEBUG] No Elasticsearch client available for shops data")
        return []

    try:
        shops_index = os.getenv("ELASTICSEARCH_SHOPS_INDEX", "shops")
        logger.debug(f"[DEBUG] Using shops index: {shops_index}")

        # Query shops index for these shop IDs
        query_body = {
            "query": {"terms": {"id": shop_ids}},
            "size": len(shop_ids),
        }

        result = es_client.search(index=shops_index, body=query_body)
        hits = result.get("hits", {}).get("hits", [])

        logger.debug(f"[DEBUG] Elasticsearch query for shops returned {len(hits)} hits")

        shops_data = []
        for hit in hits:
            source = hit.get("_source", {})
            shops_data.append(
                {
                    "id": source.get("id", ""),
                    "name": source.get("name", ""),
                    "has_warranty": source.get("has_warranty", False),
                    "city_id": source.get("city_id", None),
                    "score": source.get("score", 0),
                }
            )

        logger.debug(f"[DEBUG] Found {len(shops_data)} shops data")
        return shops_data

    except Exception as e:
        logger.error(f"[DEBUG] Error fetching shops data: {e}")
        return []


def fetch_cities_data(city_ids: List[int]) -> List[Dict[str, Any]]:
    """Fetch city details from Elasticsearch."""
    logger.debug(
        f"[DEBUG] fetch_cities_data for {len(city_ids)} city IDs: {city_ids[:5]}..."
    )

    es_client = get_elasticsearch_client()
    if not es_client:
        logger.debug("[DEBUG] No Elasticsearch client available for cities data")
        return []

    try:
        cities_index = os.getenv("ELASTICSEARCH_CITIES_INDEX", "cities")
        logger.debug(f"[DEBUG] Using cities index: {cities_index}")

        # Query cities index for these city IDs
        query_body = {
            "query": {"terms": {"id": city_ids}},
            "size": len(city_ids),
        }

        result = es_client.search(index=cities_index, body=query_body)
        hits = result.get("hits", {}).get("hits", [])

        logger.debug(
            f"[DEBUG] Elasticsearch query for cities returned {len(hits)} hits"
        )

        cities_data = []
        for hit in hits:
            source = hit.get("_source", {})
            cities_data.append(
                {
                    "id": source.get("id", ""),
                    "name": source.get("name", ""),
                    "province": source.get("province", ""),
                }
            )

        logger.debug(f"[DEBUG] Found {len(cities_data)} cities data")
        return cities_data

    except Exception as e:
        logger.error(f"[DEBUG] Error fetching cities data: {e}")
        return []


def get_product_with_enhanced_members(
    product_id: str,
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    """Get full product details with enhanced members data including shop and city information."""
    logger.debug(
        f"[DEBUG] get_product_with_enhanced_members for product_id: {product_id}"
    )

    es_client = get_elasticsearch_client()
    if not es_client:
        return None, []

    try:
        # Get product details
        index_name = os.getenv("ELASTICSEARCH_INDEX", "products_embeddings")
        product_result = es_client.get(index=index_name, id=product_id)
        product_data = product_result.get("_source", {})

        # Add the ID to the product data
        product_data["id"] = product_id

        # Get basic members data
        members_data = fetch_members_data(product_id)

        if not members_data:
            logger.debug(f"[DEBUG] No members found for product {product_id}")
            return product_data, []

        # Extract unique shop IDs
        shop_ids = list(
            set(
                [
                    member.get("shop_id")
                    for member in members_data
                    if member.get("shop_id")
                ]
            )
        )
        logger.debug(f"[DEBUG] Found {len(shop_ids)} unique shops")

        # Get shop details
        shops_data = fetch_shops_data(shop_ids)
        shops_lookup = {shop["id"]: shop for shop in shops_data}

        # Extract unique city IDs from shops
        city_ids = list(
            set([shop["city_id"] for shop in shops_data if shop.get("city_id")])
        )
        logger.debug(f"[DEBUG] Found {len(city_ids)} unique cities")

        # Get city details
        cities_data = fetch_cities_data(city_ids)
        cities_lookup = {city["id"]: city for city in cities_data}

        # Enhance members data with shop and city information
        enhanced_members = []
        for member in members_data:
            shop_id = member.get("shop_id")
            shop_info = shops_lookup.get(shop_id, {})
            city_id = shop_info.get("city_id")
            city_info = cities_lookup.get(city_id, {})

            enhanced_member = {
                **member,
                "shop_name": shop_info.get("name", "Unknown"),
                "has_warranty": shop_info.get("has_warranty", False),
                "city_id": city_id,
                "city_name": city_info.get("name", "Unknown"),
                "province": city_info.get("province", "Unknown"),
            }
            enhanced_members.append(enhanced_member)

        logger.debug(
            f"[DEBUG] Enhanced {len(enhanced_members)} members with shop/city data"
        )
        return product_data, enhanced_members

    except Exception as e:
        logger.error(f"[DEBUG] Error getting product with enhanced members: {e}")
        return None, []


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
