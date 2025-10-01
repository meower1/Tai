from __future__ import annotations
import json
import logging
import os
from typing import Optional, Dict, Any
import pandas as pd
from elasticsearch import Elasticsearch
import openai
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


class ProductFeatureAgent:
    """Enhanced product feature Q&A agent using Elasticsearch for data retrieval."""

    def __init__(self):
        self.es_client: Optional[Elasticsearch] = None
        self.openai_client: Optional[openai.OpenAI] = None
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
                api_key=api_key,
                base_url=base_url if base_url else None,
            )
            logger.info("OpenAI client initialized")

    def get_product_by_id(self, product_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve product record from Elasticsearch by product ID."""
        if not self.es_client:
            logger.error("Elasticsearch client not initialized")
            return None

        try:
            index_name = os.getenv("ELASTICSEARCH_INDEX", "products_embeddings")

            # Search for the product by ID
            query_body = {
                "query": {"term": {"id": product_id}},
                "_source": {"excludes": ["embedding"]},
                "size": 1,
            }

            result = self.es_client.search(index=index_name, body=query_body)
            hits = result.get("hits", {}).get("hits", [])

            if hits:
                return hits[0]["_source"]
            else:
                logger.warning(f"Product with ID {product_id} not found")
                return None

        except Exception as e:
            logger.error(f"Error retrieving product by ID {product_id}: {e}")
            return None

    def get_members_data(self, member_keys: list) -> pd.DataFrame:
        """Retrieve members data from Elasticsearch."""
        if not self.es_client or not member_keys:
            return pd.DataFrame()

        try:
            index_name = os.getenv("ELASTICSEARCH_MEMBERS_INDEX", "members")

            # Search for members by random_key
            query_body = {
                "query": {"terms": {"random_key": member_keys}},
                "size": len(member_keys),
            }

            result = self.es_client.search(index=index_name, body=query_body)
            hits = result.get("hits", {}).get("hits", [])

            members_data = [hit["_source"] for hit in hits]
            return pd.DataFrame(members_data)

        except Exception as e:
            logger.error(f"Error retrieving members data: {e}")
            return pd.DataFrame()

    def get_shops_data(self) -> pd.DataFrame:
        """Retrieve shops data from Elasticsearch."""
        if not self.es_client:
            return pd.DataFrame()

        try:
            index_name = os.getenv("ELASTICSEARCH_SHOPS_INDEX", "shops")

            # Get all shops (you might want to paginate this for large datasets)
            query_body = {"query": {"match_all": {}}, "size": 10000}  # Adjust as needed

            result = self.es_client.search(index=index_name, body=query_body)
            hits = result.get("hits", {}).get("hits", [])

            shops_data = [hit["_source"] for hit in hits]
            return pd.DataFrame(shops_data)

        except Exception as e:
            logger.error(f"Error retrieving shops data: {e}")
            return pd.DataFrame()

    def get_cities_data(self) -> pd.DataFrame:
        """Retrieve cities data from Elasticsearch."""
        if not self.es_client:
            return pd.DataFrame()

        try:
            index_name = os.getenv("ELASTICSEARCH_CITIES_INDEX", "cities")

            # Get all cities
            query_body = {"query": {"match_all": {}}, "size": 10000}  # Adjust as needed

            result = self.es_client.search(index=index_name, body=query_body)
            hits = result.get("hits", {}).get("hits", [])

            cities_data = [hit["_source"] for hit in hits]
            return pd.DataFrame(cities_data)

        except Exception as e:
            logger.error(f"Error retrieving cities data: {e}")
            return pd.DataFrame()

    def answer_product_question(self, product_id: str, query: str) -> Optional[str]:
        """
        Answer questions about product features or sellers.

        Args:
            product_id: The product ID to query about
            query: The user's question

        Returns:
            Answer string or None if error occurs
        """
        if not self.openai_client:
            logger.error("OpenAI client not initialized")
            return None

        # Get product record
        record = self.get_product_by_id(product_id)
        if not record:
            return "Product not found."

        # Get related data
        members_keys = record.get("members", [])
        members_df = self.get_members_data(members_keys)
        shops_df = self.get_shops_data()
        cities_df = self.get_cities_data()

        # Use the original product_agent logic
        return self._product_agent_core(record, query, members_df, shops_df, cities_df)

    def _product_agent_core(
        self,
        record: dict,
        query: str,
        members_df: pd.DataFrame,
        shops_df: pd.DataFrame,
        cities_df: pd.DataFrame,
    ) -> str:
        """Core product agent logic (adapted from original code)."""

        # Prepare extra_features string
        extra_features = record.get("extra_features", "{}")
        if isinstance(extra_features, str):
            try:
                extra_features_dict = json.loads(extra_features)
            except Exception:
                extra_features_dict = {}
        else:
            extra_features_dict = extra_features

        extra_features_str = "\n".join(
            f"- {key}: {value}" for key, value in extra_features_dict.items() if value
        )

        # Prepare members string from members_df using keys in record['members']
        members_keys = record.get("members", [])
        members_str_lines = []

        if (
            not members_df.empty
            and len(members_keys) > 0
            and not shops_df.empty
            and not cities_df.empty
        ):
            for key in members_keys:
                member_row = members_df[members_df["random_key"] == key]
                if not member_row.empty:
                    shop_id = member_row.iloc[0].get("shop_id", "Unknown")
                    price = member_row.iloc[0].get("price", "N/A")

                    # Fetch has_warranty and city_id from shops_df
                    shop_row = shops_df[shops_df["id"] == shop_id]
                    has_warranty = False
                    city_name = "Unknown"

                    if not shop_row.empty:
                        has_warranty = shop_row.iloc[0].get("has_warranty", False)
                        city_id = shop_row.iloc[0].get("city_id", None)

                        if city_id is not None and not cities_df.empty:
                            city_row = cities_df[cities_df["id"] == city_id]
                            if not city_row.empty:
                                city_name = city_row.iloc[0].get("name", "Unknown")

                    members_str_lines.append(
                        f"- {shop_id}: {price} Toman, Warranty: {has_warranty}, City: {city_name}"
                    )

        members_str = "\n".join(members_str_lines)

        # Add unique shop count to prompt context
        unique_shop_count = len(
            set([line.split(":")[0].strip() for line in members_str_lines])
        )
        template = f"""You are a Persian product assistant specializing in answering specific questions about product features and seller information.

Product Information:
- Name: {record.get("persian_name", "")}
- Extra Features:
{extra_features_str}
- Sellers:
{members_str}
- Number of unique seller stores: {unique_shop_count}

User Question: {query}

Response Rules:

1. For FEATURE questions (material, size, color, specifications):
   - Answer ONLY from Extra Features data
   - If asking about "تراکم" (density), look for "تراکم" or "density" in features
   - If asking about "متراژ" (area/size), look for "متراژ", "area", or "size" in features
   - If asking about "وضعیت" (condition), look for "condition", "وضعیت", "نو" (new), or "دست دوم" (used)
   - Provide the exact value in natural language
   - For missing information, respond: "This information is not available."

2. For PRICE questions:
   - Return ONLY the numeric value (no currency, no text)
   - For "کمترین قیمت" (minimum price): return lowest price
   - For "بیشترین قیمت" (maximum price): return highest price
   - For "متوسط قیمت" (average price): calculate and return average

3. For SELLER/SHOP questions:
   - "چند فروشگاه": return count of unique shops
   - "چند فروشگاه با ضمانت": return count of shops with warranty=true
   - Questions about specific cities: count shops in that city
   - Return ONLY the number

4. For WARRANTY questions:
   - Count shops with has_warranty=true
   - Return the count as a number

Critical: Your response must be either:
- A single number (for price/count questions)
- A brief natural language answer (for feature questions)
- "This information is not available." (when data is missing)
- The numerican values must ALWAYS be returned in English and NOT in Persian

Examples:
Q: "از چه موادی ساخته شده است؟"
A: "چوب و فلز" (if found in features) OR "This information is not available."

Q: "کمترین قیمت چقدر است؟"
A: "275000"

Q: "چند فروشگاه با ضمانت دارد؟"
A: "3"
"""

        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4.1-mini",
                messages=[{"role": "user", "content": template}],
                temperature=0,
            )

            result = response.choices[0].message.content.strip()
            return result

        except Exception as e:
            logger.error(f"Error in OpenAI API call: {e}")
            return "Sorry, I couldn't process your question at the moment."


# Convenience functions for external use
_agent_instance = None


def get_agent_instance() -> ProductFeatureAgent:
    """Get singleton instance of ProductFeatureAgent."""
    global _agent_instance
    if _agent_instance is None:
        _agent_instance = ProductFeatureAgent()
    return _agent_instance


def answer_product_question(product_id: str, query: str) -> Optional[str]:
    """
    Answer questions about product features or sellers.

    Args:
        product_id: The product ID to query about
        query: The user's question

    Returns:
        Answer string or None if error occurs
    """
    agent = get_agent_instance()
    return agent.answer_product_question(product_id, query)


if __name__ == "__main__":
    # Test the enhanced agent
    agent = ProductFeatureAgent()

    # Test with a sample product ID and query
    test_product_id = "matdva"  # Example from your original code
    test_query = "قیمت این محصول چقدر است؟"

    result = agent.answer_product_question(test_product_id, test_query)
    print(f"Question: {test_query}")
    print(f"Answer: {result}")
