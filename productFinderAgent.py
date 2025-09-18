from typing import Tuple, Dict, Any
from elasticsearch import Elasticsearch
from langchain.chat_models import ChatOpenAI
from langchain.embeddings import OpenAIEmbeddings
import re
import json
import time
from datetime import datetime


class ProductSearchAgent:
    def __init__(
        self,
        es_host: str,
        index_name: str,
        openai_api_key: str,
        openai_base_url: str = None,
        es_user: str = None,
        es_password: str = None,
    ):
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
        if openai_base_url:
            self.chat_model = ChatOpenAI(
                api_key=openai_api_key,
                model="gpt-4.1-mini",
                temperature=0,
                base_url=openai_base_url,
            )
            self.embedding_model = OpenAIEmbeddings(
                api_key=openai_api_key,
                model="text-embedding-3-small",
                base_url=openai_base_url,
            )
        else:
            self.chat_model = ChatOpenAI(
                openai_api_key=openai_api_key, model="gpt-4.1-mini", temperature=0
            )
            self.embedding_model = OpenAIEmbeddings(
                openai_api_key=openai_api_key, model="text-embedding-3-small"
            )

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

        # Time the LLM call
        llm_start = time.time()
        response = self.chat_model.call_as_llm(prompt)
        llm_end = time.time()

        exact_query = response.strip() if response else "{}"
        end_time = time.time()

        timing_info = {
            "llm_processing_time": llm_end - llm_start,
            "total_clean_query_time": end_time - start_time,
            "llm_raw_response": response,
            "llm_cleaned_response": exact_query,
        }

        return exact_query, timing_info

    def build_search_body(self, query: str, query_embedding: list, top_k: int) -> dict:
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
    ) -> Tuple[str, dict, Dict[str, Any]]:
        """Search for products and return detailed timing information."""
        import json

        # Overall timing
        total_start = time.time()
        timing_details = {
            "timestamp": datetime.now().isoformat(),
            "user_input": user_input,
            "top_k": top_k,
        }

        # Use clean_query to get exact query JSON string with timing
        clean_start = time.time()
        exact_query_json, clean_timing = self.clean_query(user_input)
        clean_end = time.time()

        timing_details.update(
            {"query_cleaning": {**clean_timing, "total_time": clean_end - clean_start}}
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
        query_embedding = self.embedding_model.embed_query(combined_query)
        embedding_end = time.time()

        timing_details["embedding_generation_time"] = embedding_end - embedding_start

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


if __name__ == "__main__":
    # Simple test for ProductSearchAgent with auth and base url parameters
    agent = ProductSearchAgent(
        es_host="https://tailastic.darkube.app",
        index_name="products_embeddings",
        openai_api_key="trb-5e5dbed606284c68df-d9cc-401b-8fb5-dabe83edbcf8",
        openai_base_url="https://turbo.torob.com/v1",
        es_user="elastic",
        es_password="S2asdPBBvEqze1XWZpmwpYDz5JShnWFr",
    )

    # Mock user input
    user_input = (
        "عرض پارچه تریکو جودون 1/30 لاکرا گردباف نوریس به رنگ زرد طلایی چقدر است؟"
    )

    print("🚀 PRODUCT SEARCH AGENT TEST")
    print("=" * 60)
    print(f"📝 User Input: {user_input}")
    print()

    # Call search method with timing
    print("🔍 Starting search with detailed timing and logging...")
    print("-" * 60)
    top_id, top_doc, timing_details = agent.search(user_input)

    print("\n" + "🎯 SEARCH RESULTS")
    print("=" * 60)
    print(f"🆔 Base Random Key (ID): {top_id if top_id else 'No results found'}")

    if top_doc:
        print(f"📦 Product Name (Persian): {top_doc.get('persian_name', 'N/A')}")
        print(f"📦 Product Name (English): {top_doc.get('english_name', 'N/A')}")
        print(f"🏷️  Category ID: {top_doc.get('category_id', 'N/A')}")
        print(f"🏭 Brand ID: {top_doc.get('brand_id', 'N/A')}")
        print(f"✨ Extra Features: {top_doc.get('extra_features', 'N/A')}")
        print(f"📝 Features Text: {top_doc.get('extra_features_text', 'N/A')}")
        print(f"🔗 Combined Text: {top_doc.get('combined_text', 'N/A')}")
        print(f"📊 Embedding Dimension: {top_doc.get('embedding_dimension', 'N/A')}")
        print(f"📅 Created At: {top_doc.get('created_at', 'N/A')}")
        print(f"🏪 Members: {top_doc.get('members', 'N/A')}")
        image_url = str(top_doc.get("image_url", "N/A"))
        print(f"🖼️  Image URL: {image_url[:80]}{'...' if len(image_url) > 80 else ''}")
    else:
        print("❌ No product found")

    print("\n" + "🤖 LLM PROCESSING DETAILS")
    print("=" * 60)
    query_cleaning = timing_details.get("query_cleaning", {})
    print(f"📥 LLM Raw Response: {query_cleaning.get('llm_raw_response', 'N/A')}")
    print(
        f"🧹 LLM Cleaned Response: {query_cleaning.get('llm_cleaned_response', 'N/A')}"
    )
    print(f"🎯 Parsed Query: {timing_details.get('cleaned_query', {})}")
    print(
        f"🔗 Combined Search Query: {timing_details.get('combined_search_query', 'N/A')}"
    )

    print("\n" + "⏱️ PERFORMANCE METRICS")
    print("=" * 60)
    print(
        f"🤖 LLM Processing Time:      {query_cleaning.get('llm_processing_time', 0):.4f}s"
    )
    print(
        f"🎯 Embedding Generation:     {timing_details.get('embedding_generation_time', 0):.4f}s"
    )
    print(
        f"🔍 Elasticsearch Query:      {timing_details.get('elasticsearch_query_time', 0):.4f}s"
    )
    print(
        f"📊 JSON Parsing:             {timing_details.get('json_parsing_time', 0):.4f}s"
    )
    print(
        f"🔧 Query Preparation:        {timing_details.get('query_preparation_time', 0):.4f}s"
    )
    print(
        f"🏗️  Search Body Build:        {timing_details.get('search_body_build_time', 0):.4f}s"
    )
    print(
        f"📋 Result Parsing:           {timing_details.get('result_parsing_time', 0):.4f}s"
    )
    print("-" * 60)
    print(
        f"⏱️  TOTAL RESPONSE TIME:      {timing_details.get('total_response_time', 0):.4f}s"
    )
    print(f"📊 Results Found:            {timing_details.get('results_found', 0)}")
    print(
        f"📏 Response Size:            {timing_details.get('elasticsearch_response_size', 0)} chars"
    )

    # Performance breakdown
    total_time = timing_details.get("total_response_time", 0)
    if total_time > 0:
        print(f"\n📈 PERFORMANCE BREAKDOWN")
        print("=" * 60)
        llm_time = query_cleaning.get("llm_processing_time", 0)
        embedding_time = timing_details.get("embedding_generation_time", 0)
        es_time = timing_details.get("elasticsearch_query_time", 0)
        other_time = total_time - llm_time - embedding_time - es_time

        print(
            f"🤖 LLM Processing:       {llm_time:6.4f}s ({llm_time/total_time*100:5.1f}%)"
        )
        print(
            f"🎯 Embedding Generation: {embedding_time:6.4f}s ({embedding_time/total_time*100:5.1f}%)"
        )
        print(
            f"🔍 Elasticsearch Query:  {es_time:6.4f}s ({es_time/total_time*100:5.1f}%)"
        )
        print(
            f"⚙️  Other Processing:     {other_time:6.4f}s ({other_time/total_time*100:5.1f}%)"
        )

        # Identify bottleneck
        bottleneck = max(
            [
                ("LLM Processing", llm_time),
                ("Embedding Generation", embedding_time),
                ("Elasticsearch Query", es_time),
                ("Other Processing", other_time),
            ],
            key=lambda x: x[1],
        )
        print(f"\n🐌 Slowest Component: {bottleneck[0]} ({bottleneck[1]:.4f}s)")

    print(f"\n📅 Timestamp: {timing_details.get('timestamp', 'N/A')}")

    # Basic assertions
    assert isinstance(top_id, str)
    assert isinstance(top_doc, dict)
    assert isinstance(timing_details, dict)

    print("\n✅ Timed search test passed.")
    if top_doc:
        print(f"🎯 Found product: {top_doc.get('persian_name', 'N/A')} ({top_id})")
