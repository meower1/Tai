from __future__ import annotations
import json
import logging
import os
from typing import Any, Dict, List, Optional
from elasticsearch import Elasticsearch
import openai
from dotenv import load_dotenv
from productFeatureQnAAgent import ProductFeatureAgent

load_dotenv()

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class SearchAgent:
    """AI-powered search agent that processes Persian product queries."""

    def __init__(self):
        self.es_client: Optional[Elasticsearch] = None
        self.openai_client: Optional[openai.OpenAI] = None
        self.feature_agent: Optional[ProductFeatureAgent] = None
        self._setup_clients()

    def _setup_clients(self) -> None:
        """Initialize Elasticsearch and OpenAI clients."""
        # Setup Elasticsearch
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
            logger.info(f"Elasticsearch client initialized: {es_host}")

        # Setup OpenAI
        api_key = os.getenv("OPENAI_API_KEY")
        base_url = os.getenv("OPENAI_BASE_URL")

        if api_key:
            self.openai_client = openai.OpenAI(
                api_key=api_key, base_url=base_url if base_url else None
            )
            logger.info(f"OpenAI client initialized")

        # Initialize ProductFeatureAgent
        self.feature_agent = ProductFeatureAgent()

    def _convert_persian_digits(self, text: str) -> str:
        """Convert Persian digits to English digits."""
        persian_to_english = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")
        return text.translate(persian_to_english)

    def process_query(self, raw_query: str) -> Dict[str, Any]:
        """
        Process a raw user query and return search results.

        Args:
            raw_query: The raw user input in Persian

        Returns:
            Dict containing search results and metadata
        """
        logger.info(f"Processing query: {raw_query}")

        # Step 1: Clean query and detect features
        query_analysis = self._analyze_query(raw_query)

        # Step 2: Generate embedding
        embedding = self._generate_embedding(query_analysis["cleaned_query"])
        if not embedding:
            return {
                "asked_extra_features": query_analysis["asked_extra_features"],
                "contains_product_code": query_analysis["contains_product_code"],
                "cleaned_query": query_analysis["cleaned_query"],
                "products": [],
                "top_product_id": None,
                "message": None,
                "base_random_keys": [],
                "member_random_keys": [],
            }

        # Step 3: Vector search
        products = self._vector_search(embedding, top_k=10)

        # Get initial top product ID
        top_product_id = products[0]["product_id"] if products else None

        # Prepare initial result
        result = {
            "asked_extra_features": query_analysis["asked_extra_features"],
            "contains_product_code": query_analysis["contains_product_code"],
            "cleaned_query": query_analysis["cleaned_query"],
            "top_product_id": top_product_id,
            "products": products,
            "message": None,
            "base_random_keys": [top_product_id] if top_product_id else [],
            "member_random_keys": [],
        }

        # Step 4: Handle different scenarios based on flags and priority
        if query_analysis["contains_product_code"] and products:
            # Refine results based on product code
            result = self._refine_product_code_results(result)

            # If also asking about features (Scenario 3), get the feature answer
            if query_analysis["asked_extra_features"]:
                top_product_id = result["top_product_id"]
                if top_product_id:
                    feature_answer = self.feature_agent.answer_product_question(
                        top_product_id, raw_query
                    )
                    if feature_answer:
                        # For pricing questions with product code, return price in message
                        result["message"] = feature_answer
                        # Keep the base_random_keys as well for product identification

        # Step 5: Handle feature questions without product code (Scenario 2)
        elif query_analysis["asked_extra_features"] and products:
            # Use the top product for feature questions
            top_product_id = result["top_product_id"]
            if top_product_id:
                feature_answer = self.feature_agent.answer_product_question(
                    top_product_id, raw_query
                )
                if feature_answer:
                    # For feature questions, return the answer in message field
                    result["message"] = feature_answer
                    # Clear product keys as per scenario 2 pattern
                    result["base_random_keys"] = []
                    result["member_random_keys"] = []

        return result

    def _refine_product_code_results(
        self, initial_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Refine search results when a product code is detected.
        Uses GPT-4.1-nano to accurately match product codes/models.

        Args:
            initial_result: The initial search results with products

        Returns:
            Refined results with reordered products and updated top_product_id
        """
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

            # Update the initial result with refined data
            return {
                "asked_extra_features": initial_result["asked_extra_features"],
                "contains_product_code": initial_result["contains_product_code"],
                "cleaned_query": initial_result["cleaned_query"],
                "top_product_id": refined_result.get("top_product_id"),
                "products": refined_result.get("products", initial_result["products"]),
                "message": initial_result["message"],
                "base_random_keys": (
                    [refined_result.get("top_product_id")]
                    if refined_result.get("top_product_id")
                    else []
                ),
                "member_random_keys": initial_result["member_random_keys"],
            }

        except (json.JSONDecodeError, Exception) as e:
            logger.error(f"Error in product code refinement: {e}")
            # Return original result if refinement fails
            return initial_result

    def _build_refinement_prompt(
        self, cleaned_query: str, products: List[Dict[str, Any]]
    ) -> str:
        """Build the refinement prompt for product code matching."""
        products_json = json.dumps(products, ensure_ascii=False)

        return f"""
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

    def _analyze_query(self, raw_query: str) -> Dict[str, Any]:
        """Analyze query using AI agent to clean it and detect features."""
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

            # Ensure Persian digits are converted
            result["cleaned_query"] = self._convert_persian_digits(
                result.get("cleaned_query", "")
            )

            return {
                "cleaned_query": result.get("cleaned_query", ""),
                "contains_product_code": bool(
                    result.get("contains_product_code", False)
                ),
                "asked_extra_features": bool(result.get("asked_extra_features", False)),
            }

        except (json.JSONDecodeError, Exception) as e:
            logger.error(f"Error in query analysis: {e}")
            return {
                "cleaned_query": self._convert_persian_digits(raw_query.strip()),
                "contains_product_code": False,
                "asked_extra_features": False,
            }

    def _build_analysis_prompt(self, raw_query: str) -> str:
        """Build the analysis prompt for the AI agent."""
        return f"""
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

Set to false when:
- User only states preferences without questions
- Includes conditional phrases like "اگر موجود دارید" (not a question about current availability)
- Mentions attributes as part of product description

Output Format:
{{
    "cleaned_query": "cleaned Persian product name",
    "contains_product_code": true/false,
    "asked_extra_features": true/false
}}

Examples:

Input: سلام، من به دنبال خرید ساعت دیواری مدرن فلزی سایز 60 مدل 122 هستم. (پس کرایه) اگر موجود دارید لطفا راهنمایی کنید. ممنون.
Output: {{"cleaned_query": "ساعت دیواری مدرن فلزی سایز 60 مدل 122 پس کرایه", "contains_product_code": true, "asked_extra_features": false}}

Input: تراکم قالی فرش 1200 شانه برجسته نقشه برکه زمینه یاسی - 12 متری چقدر است؟
Output: {{"cleaned_query": "قالی فرش 1200 شانه برجسته نقشه برکه زمینه یاسی 12 متری", "contains_product_code": false, "asked_extra_features": true}}

Input: آبمیوه گیری جنرال مدل GE9845 چند کاره: این پایه چند فروشگاه با ضمانت دارد؟
Output: {{"cleaned_query": "آبمیوه گیری جنرال مدل GE9845 چند کاره", "contains_product_code": true, "asked_extra_features": true}}

Input: آیا می‌توانید به من بگویید که وضعیت محصول "رولت خوری دست ساز سرامیکی رودخانه" از نظر نو یا دست دوم بودن چگونه است؟
Output: {{"cleaned_query": "رولت خوری دست ساز سرامیکی رودخانه", "contains_product_code": false, "asked_extra_features": true}}

Input: می‌خواستم بپرسم اندازه و متراژ فرش طلایی جدید الماس سیلور 1200 شانه چقدر است؟
Output: {{"cleaned_query": "فرش طلایی جدید الماس سیلور 1200 شانه", "contains_product_code": false, "asked_extra_features": true}}

Input: {raw_query}
Output:"""

    def _generate_embedding(self, text: str) -> List[float]:
        """Generate embedding for the cleaned query."""
        if not self.openai_client or not text.strip():
            return []

        try:
            response = self.openai_client.embeddings.create(
                model="text-embedding-3-small",
                input=text.strip(),
            )
            return response.data[0].embedding

        except Exception as e:
            logger.error(f"Error generating embedding: {e}")
            return []

    def _vector_search(
        self, embedding: List[float], top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """Perform vector search using Elasticsearch."""
        if not self.es_client or not embedding:
            return []

        try:
            index_name = os.getenv("ELASTICSEARCH_INDEX", "products_embeddings")

            query_body = {
                "knn": {
                    "field": "embedding",
                    "query_vector": embedding,
                    "k": top_k,
                    "num_candidates": top_k * 10,
                },
                "_source": {"excludes": ["embedding"]},
                "size": top_k,
            }

            result = self.es_client.search(index=index_name, body=query_body)
            hits = result.get("hits", {}).get("hits", [])

            products = []
            for i, hit in enumerate(hits):
                source = hit["_source"]
                products.append(
                    {
                        "product_id": source.get("id", f"unknown_{i}"),
                        "product_title": source.get(
                            "persian_name", source.get("english_name", "نامشخص")
                        ),
                    }
                )

            return products

        except Exception as e:
            logger.error(f"Error in vector search: {e}")
            return []


def search_products(query: str) -> Dict[str, Any]:
    """
    Search for products using the AI agent.

    Args:
        query: Raw Persian user query

    Returns:
        Dictionary with search results and metadata
    """
    agent = SearchAgent()
    return agent.process_query(query)


if __name__ == "__main__":
    # Test scenario
    test_query = "سلام، من به دنبال خرید ساعت دیواری مدرن فلزی سایز 60 مدل 122 هستم. (پس کرایه) اگر موجود دارید لطفا راهنمایی کنید. ممنون."
    result = search_products(test_query)
    print(json.dumps(result, ensure_ascii=False, indent=2))
