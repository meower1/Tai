from __future__ import annotations

import copy
from typing import Any, Dict

import json
import pytest

from app.services.product_search import SearchAgent


class DummyComparisonAgent:
    def __init__(self, response: Dict[str, Any]) -> None:
        self._response = response
        self.called_with: Dict[str, Any] | None = None

    def compare_products(self, product_ids, query):  # pragma: no cover - simple proxy
        self.called_with = {"product_ids": product_ids, "query": query}
        return self._response


class DummyFeatureAgent:
    def __init__(self) -> None:
        self.requested_ids: list[str] = []

    def get_product_by_id(self, product_id: str) -> Dict[str, Any]:
        self.requested_ids.append(product_id)
        return {
            "extra_features": json.dumps({"feature": f"value-{product_id}"}),
        }


@pytest.fixture
def comparison_query_analysis() -> Dict[str, Any]:
    return {
        "cleaned_query": "ماگ فانتزی مقایسه",
        "contains_product_code": False,
        "asked_extra_features": False,
        "compares_products": True,
        "compared_products": [
            {
                "product_id": "prod-a",
                "product_title": "Product A",
                "products": [
                    {
                        "product_id": "prod-a",
                        "product_title": "Product A",
                        "_debug_score": 0.95,
                    }
                ],
            },
            {
                "product_id": "prod-b",
                "product_title": "Product B",
                "products": [],
            },
        ],
    }


def test_process_query_uses_comparison_flow(monkeypatch, comparison_query_analysis):
    agent = SearchAgent()

    monkeypatch.setenv("DEBUG", "true")

    dummy_response = {
        "message": "ماگ لته خوری به دلیل طراحی فانتزی برای نوجوان جذاب‌تر است.",
        "best_product_id": "prod-b",
    }
    agent.comparison_agent = DummyComparisonAgent(dummy_response)
    agent.feature_agent = DummyFeatureAgent()

    def fake_analyze(self, raw_query: str) -> Dict[str, Any]:
        return copy.deepcopy(comparison_query_analysis)

    monkeypatch.setattr(SearchAgent, "_analyze_query", fake_analyze)

    result = agent.process_query("کدام ماگ بهتر است؟", top_k=3)

    assert result["message"] == dummy_response["message"]
    assert result["base_random_keys"] == ["prod-b"]
    assert result["member_random_keys"] == []
    assert result["compares_products"] is True
    assert result["compared_products"] == ["prod-a", "prod-b"]

    product_ids = {item["product_id"] for item in result["products"]}
    assert product_ids == {"prod-a", "prod-b"}

    called = agent.comparison_agent.called_with
    assert called is not None
    assert called["product_ids"] == ["prod-a", "prod-b"]
    assert "ماگ بهتر" in called["query"]

    comparison_debug = result.get("comparison_debug")
    assert comparison_debug is not None
    assert comparison_debug["best_product_id"] == "prod-b"
    assert len(comparison_debug["products"]) == 2
    for entry in comparison_debug["products"]:
        assert entry["top_product_id"] in {"prod-a", "prod-b"}
        assert isinstance(entry["search_results"], list)
        assert "extra_features" in entry
