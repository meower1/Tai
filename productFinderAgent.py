from typing import Tuple, Dict, Any
from elasticsearch import Elasticsearch
from langchain.chat_models import ChatOpenAI
from langchain.embeddings import OpenAIEmbeddings
import os
import re
import json
import time
from datetime import datetime
import math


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
            "Convert the user query into a concise Persian product search phrase.\n"
            "Return only JSON in this format:\n"
            '{"persian_name": "..."}\n'
            "\n"
            "Rules:\n"
            "- Remove greetings, fillers, slang (سلام، داداشم، لطفاً، میخوام).\n"
            "- Preserve all useful product attributes (مدل، سایز، رنگ، کد).\n"
            "- Keep the text purely in Persian; do not translate to English.\n"
            "- Output only valid JSON, nothing else.\n"
            "\n"
            "Examples:\n"
            "Input: من یه میز قهوه ای کد 225 میخوام داداشم\n"
            'Output: {"persian_name": "میز قهوه ای کد 225"}\n'
            "\n"
            "Input: سلام یه گوشی سامسونگ A52 لطفاً\n"
            'Output: {"persian_name": "گوشی سامسونگ A52"}\n'
            "\n"
            "Input: کفش نایک مشکی سایز 42\n"
            'Output: {"persian_name": "کفش نایک مشکی سایز 42"}\n'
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
        # Hybrid search: combine textual multi_match (should) with a top-level kNN clause
        # so both lexical and vector signals contribute. This mirrors the original
        # implementation: multi_match (best_fields) + top-level knn.

        base = {
            "_source": [
                "id",
                "english_name",
                "persian_name",
                "extra_features",
                "embedding",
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

        body = {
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
            # Attach knn at top-level so vector scoring is included (cluster-dependent)
            "knn": {
                "field": "embedding",
                "query_vector": query_embedding,
                "k": top_k,
                "num_candidates": max(10, top_k * 2),
                "boost": 0.7,
            },
        }

        body.update(base)
        return body

    def search(
        self, user_input: str, top_k: int = 10, explain: bool = False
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
            exact_query = {"persian_name": user_input}
        parse_end = time.time()

        timing_details["json_parsing_time"] = parse_end - parse_start

        # Prepare the Persian-only query for multi_match and embedding
        query_prep_start = time.time()
        combined_query = exact_query.get("persian_name", "").strip()
        if not combined_query:
            combined_query = user_input.strip()
        query_prep_end = time.time()

        timing_details["query_preparation_time"] = query_prep_end - query_prep_start

        # Generate embedding from the Persian query only
        embedding_start = time.time()
        query_embedding = self.embedding_model.embed_query(combined_query)
        embedding_end = time.time()

        timing_details["embedding_generation_time"] = embedding_end - embedding_start
        # Embedding diagnostics for debugging
        try:
            timing_details["embedding_len"] = len(query_embedding)
            timing_details["embedding_sample"] = query_embedding[:5]
        except Exception:
            timing_details["embedding_len"] = None
            timing_details["embedding_sample"] = None

        # Build ES search body
        body_build_start = time.time()
        body = self.build_search_body(combined_query, query_embedding, top_k)
        # attach explain if requested (controlled by caller)
        if explain:
            body["explain"] = True
        body_build_end = time.time()

        timing_details["search_body_build_time"] = body_build_end - body_build_start

        # Perform search
        es_start = time.time()
        try:
            result = self.es.search(index=self.index_name, body=body)
        except Exception as e:
            es_end = time.time()
            timing_details["elasticsearch_query_time"] = es_end - es_start
            timing_details.update({"error": str(e)})
            return "", {}, timing_details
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

        # Capture a lightweight view of the top results for debugging and evaluation
        top_hits = []

        def _extract_scores_from_explanation(expl: dict) -> tuple[float, float]:
            """
            Conservative parser for ES explanation:
            - Prefer immediate child details (clause-level contributions).
            - Pick the single best candidate per signal rather than summing all matches.
            - Accept several alternative keywords for vector contributions.
            """

            def desc_has(node, keywords):
                d = str(node.get("description", "")).lower()
                return any(k in d for k in keywords)

            if not expl or not isinstance(expl, dict):
                return 0.0, 0.0

            # Try immediate clause-level children
            text_score = 0.0
            vector_score = 0.0
            children = expl.get("details", []) or []
            for child in children:
                try:
                    if desc_has(
                        child,
                        [
                            "knn",
                            "embedding",
                            "dotproduct",
                            "dot product",
                            "cosine",
                            "approx",
                            "approximate",
                            "vector",
                        ],
                    ):
                        vector_score = float(child.get("value", 0.0) or 0.0)
                    elif desc_has(
                        child,
                        [
                            "multi_match",
                            "match",
                            "term",
                            "field",
                            "text",
                            "score",
                            "weight",
                        ],
                    ):
                        text_score = float(child.get("value", 0.0) or 0.0)
                except Exception:
                    continue

            # If not found in immediate children, search deeper and pick the best candidate
            if vector_score == 0.0:
                best_vec = 0.0

                def walk_for_best_vec(node):
                    nonlocal best_vec
                    if not isinstance(node, dict):
                        return
                    if desc_has(
                        node,
                        [
                            "knn",
                            "embedding",
                            "dotproduct",
                            "dot product",
                            "cosine",
                            "approx",
                        ],
                    ):
                        try:
                            v = float(node.get("value", 0.0) or 0.0)
                            if v > best_vec:
                                best_vec = v
                        except Exception:
                            pass
                    for c in node.get("details", []) or []:
                        walk_for_best_vec(c)

                walk_for_best_vec(expl)
                vector_score = best_vec

            if text_score == 0.0:
                best_text = 0.0

                def walk_for_best_text(node):
                    nonlocal best_text
                    if not isinstance(node, dict):
                        return
                    if desc_has(
                        node,
                        ["multi_match", "match", "term", "field", "text", "weight"],
                    ):
                        try:
                            v = float(node.get("value", 0.0) or 0.0)
                            if v > best_text:
                                best_text = v
                        except Exception:
                            pass
                    for c in node.get("details", []) or []:
                        walk_for_best_text(c)

                walk_for_best_text(expl)
                text_score = best_text

            return text_score, vector_score

        for rank, hit in enumerate(hits[:top_k], start=1):
            source = hit.get("_source", {})
            explanation = hit.get("_explanation") or hit.get("_explain") or {}
            # if explain flag is enabled, dump raw explanation for offline inspection
            explanation_file = None
            if explain and explanation:
                try:
                    base_dir = os.path.join(
                        os.path.dirname(__file__), "es_explanations"
                    )
                    os.makedirs(base_dir, exist_ok=True)
                    explanation_file = os.path.join(
                        base_dir,
                        f"es_explanation_{source.get('id', 'unknown')}_{rank}.json",
                    )
                    with open(explanation_file, "w", encoding="utf-8") as ef:
                        json.dump(explanation, ef, ensure_ascii=False, indent=2)
                except Exception:
                    explanation_file = None
            text_s, vector_s = _extract_scores_from_explanation(explanation)

            # Prefer vector score from ES explanation if available; otherwise compute local cosine
            reported_vector_score = 0.0
            vector_norm = 0.0

            # Parse vector score from explanation (if present)
            try:
                if vector_s and float(vector_s) > 0:
                    reported_vector_score = float(vector_s)
                    # If ES gave a dot-product-like value, it may be >1; try to bound by 1.0
                    if reported_vector_score > 1.0:
                        # treat large explanation values as unnormalized; we'll use local cosine instead
                        reported_vector_score = 0.0
                # If not found in explanation, compute cosine locally if embedding exists
                if reported_vector_score == 0.0:
                    doc_emb = source.get("embedding")
                    if (
                        doc_emb
                        and isinstance(doc_emb, (list, tuple))
                        and query_embedding
                    ):
                        if len(doc_emb) == len(query_embedding):
                            dot = sum(
                                float(a) * float(b)
                                for a, b in zip(query_embedding, doc_emb)
                            )
                            na = math.sqrt(
                                sum(float(a) * float(a) for a in query_embedding)
                            )
                            nb = math.sqrt(sum(float(b) * float(b) for b in doc_emb))
                            reported_vector_score = (
                                dot / (na * nb) if na and nb else 0.0
                            )
            except Exception:
                reported_vector_score = 0.0

            # Normalize vector from [-1,1] to [0,1]
            try:
                vector_norm = (float(reported_vector_score) + 1.0) / 2.0
            except Exception:
                vector_norm = 0.0

            # Normalize text_score using a log scale to reduce the BM25 magnitude
            try:
                text_val = float(text_s) if text_s and text_s > 0 else 0.0
                text_norm = (
                    math.log1p(text_val) / (1.0 + math.log1p(text_val))
                    if text_val > 0
                    else 0.0
                )
            except Exception:
                text_norm = 0.0

            # Decide winning method by normalized values
            if vector_norm > text_norm:
                winning = "knn_vector"
            elif text_norm > vector_norm:
                winning = "multi_match_text"
            else:
                winning = "tie_or_unknown"

            top_hits.append(
                {
                    "rank": rank,
                    "score": hit.get("_score"),
                    "id": source.get("id"),
                    "persian_name": source.get("persian_name"),
                    "english_name": source.get("english_name"),
                    "extra_features": source.get("extra_features"),
                    "explanation_file": explanation_file,
                    "text_score": text_s,
                    "vector_score": reported_vector_score,
                    "winning_method": winning,
                }
            )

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
                "top_hits_preview": top_hits,
                "explain_enabled": bool(explain),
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
        "من دنبال فرشینه مخمل با ترمزگیر و عرض ۱ متر، طرح آشپزخانه با کد ۰۴ هستم."
    )

    print("🚀 PRODUCT SEARCH AGENT TEST")
    print("=" * 60)
    print(f"📝 User Input: {user_input}")
    print()

    # Call search method with timing (enable explanation dumps)
    print("🔍 Starting search with detailed timing and logging (explain=True)...")
    print("-" * 60)
    top_id, top_doc, timing_details = agent.search(user_input, top_k=3, explain=True)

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

    top_hits = timing_details.get("top_hits_preview", [])
    if top_hits:
        print("\n" + "🏆 TOP RESULTS")
        print("=" * 60)
        for hit in top_hits:
            score = hit.get("score")
            score_text = f"{score:.4f}" if isinstance(score, (int, float)) else "N/A"
            print(
                f"#{hit['rank']} | score={score_text} | id={hit['id']} | "
                f"{hit['persian_name']} | text_score={hit.get('text_score', 0):.4f} | "
                f"vector_score={hit.get('vector_score', 0):.4f} | method={hit.get('winning_method')}"
            )
    else:
        print("\nNo additional hits to display.")

    # If explanations were written, show their paths
    if timing_details.get("explain_enabled"):
        print("\nExplanation dump files:")
        for hit in top_hits:
            ef = hit.get("explanation_file")
            if ef:
                print(f" - {ef}")
            else:
                print(f" - (no file for id={hit.get('id')})")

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
