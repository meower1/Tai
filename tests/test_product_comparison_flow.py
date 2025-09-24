from __future__ import annotations

import copy
from typing import Any, Dict

import json
import pytest

from app.services.product_search import SearchAgent
from app.services.product_comparison import ProductComparisonAgent


class DummyFeatureAgent:
    def __init__(self) -> None:
        self.products: Dict[str, Dict[str, Any]] = {
            "prod-a": {
                "persian_name": "ماگ طرح هندوانه",
                "english_name": "Watermelon Mug",
                "extra_features": {"style": "کارتونی", "audience": "کودک"},
                "members": ["ma1", "ma2"],
            },
            "prod-b": {
                "persian_name": "ماگ طرح فانتزی",
                "english_name": "Fantasy Latte Mug",
                "extra_features": {"style": "فانتزی", "audience": "نوجوان"},
                "members": ["mb1", "mb2", "mb3"],
            },
        }

        self.members: Dict[str, Dict[str, Any]] = {
            "ma1": {
                "random_key": "ma1",
                "shop_id": "shop-1",
                "price": 1500000,
            },
            "ma2": {
                "random_key": "ma2",
                "shop_id": "shop-2",
                "price": 1600000,
            },
            "mb1": {
                "random_key": "mb1",
                "shop_id": "shop-3",
                "price": 1400000,
            },
            "mb2": {
                "random_key": "mb2",
                "shop_id": "shop-4",
                "price": 1350000,
            },
            "mb3": {
                "random_key": "mb3",
                "shop_id": "shop-5",
                "price": 1700000,
            },
        }

        self.shops: Dict[str, Dict[str, Any]] = {
            "shop-1": {
                "id": "shop-1",
                "city_id": 1,
                "has_warranty": True,
                "score": 4.5,
            },
            "shop-2": {
                "id": "shop-2",
                "city_id": 2,
                "has_warranty": False,
                "score": 3.8,
            },
            "shop-3": {
                "id": "shop-3",
                "city_id": 1,
                "has_warranty": False,
                "score": 4.2,
            },
            "shop-4": {
                "id": "shop-4",
                "city_id": 1,
                "has_warranty": True,
                "score": 4.9,
            },
            "shop-5": {
                "id": "shop-5",
                "city_id": 3,
                "has_warranty": False,
                "score": 4.1,
            },
        }

        self.cities: Dict[Any, Dict[str, Any]] = {
            1: {"id": 1, "name": "مشهد"},
            2: {"id": 2, "name": "تهران"},
            3: {"id": 3, "name": "شیراز"},
        }

        self.requested_ids: list[str] = []

    def get_product_by_id(self, product_id: str) -> Dict[str, Any]:
        self.requested_ids.append(product_id)
        data = self.products.get(product_id)
        if not data:
            return {}
        return {
            "persian_name": data.get("persian_name"),
            "english_name": data.get("english_name"),
            "extra_features": data.get("extra_features"),
            "members": data.get("members", []),
        }

    def get_members_data(self, member_keys: list[str]) -> list[Dict[str, Any]]:
        return [self.members[key] for key in member_keys if key in self.members]

    def get_shops_lookup(self, shop_ids: list[str]) -> Dict[str, Dict[str, Any]]:
        lookup: Dict[str, Dict[str, Any]] = {}
        for shop_id in shop_ids:
            if shop_id in self.shops:
                lookup[str(shop_id)] = self.shops[shop_id]
            elif shop_id.isdigit() and int(shop_id) in self.shops:
                lookup[shop_id] = self.shops[int(shop_id)]
        return lookup

    def get_cities_lookup(self, city_ids: list[Any]) -> Dict[str, Dict[str, Any]]:
        lookup: Dict[str, Dict[str, Any]] = {}
        for city_id in city_ids:
            if city_id in self.cities:
                lookup[str(city_id)] = self.cities[city_id]
            elif isinstance(city_id, str) and city_id.isdigit():
                numeric_id = int(city_id)
                if numeric_id in self.cities:
                    lookup[city_id] = self.cities[numeric_id]
        return lookup


class DummyCompletion:
    def __init__(self, content: str) -> None:
        self.choices = [DummyChoice(content)]


class DummyChoice:
    def __init__(self, content: str) -> None:
        self.message = DummyMessage(content)


class DummyMessage:
    def __init__(self, content: str) -> None:
        self.content = content


class DummyChatCompletions:
    def __init__(self, content: str) -> None:
        self._content = content
        self.last_call: Dict[str, Any] | None = None

    def create(self, model: str, messages: list[Dict[str, Any]], temperature: float) -> DummyCompletion:  # pragma: no cover - simple plumbing
        self.last_call = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        return DummyCompletion(self._content)


class DummyChat:
    def __init__(self, content: str) -> None:
        self.completions = DummyChatCompletions(content)


class DummyOpenAIClient:
    def __init__(self, content: str) -> None:
        self.chat = DummyChat(content)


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

    dummy_feature_agent = DummyFeatureAgent()
    dummy_response = {
        "message": "ماگ لته خوری به دلیل طراحی فانتزی برای نوجوان جذاب‌تر است.",
        "best_product_id": "prod-b",
    }

    comparison_agent = ProductComparisonAgent()
    comparison_agent.feature_agent = dummy_feature_agent
    comparison_agent.openai_client = DummyOpenAIClient(json.dumps(dummy_response))

    agent.comparison_agent = comparison_agent
    agent.feature_agent = dummy_feature_agent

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

    last_call = comparison_agent.openai_client.chat.completions.last_call
    assert last_call is not None
    assert last_call["model"] == "gpt-4.1-mini"
    joined_messages = " ".join(
        segment.get("content", "") for segment in last_call["messages"] if isinstance(segment, dict)
    )
    assert "ماگ" in joined_messages

    comparison_debug = result.get("comparison_debug")
    assert comparison_debug is not None
    assert comparison_debug["best_product_id"] == "prod-b"
    assert len(comparison_debug["products"]) == 2
    for entry in comparison_debug["products"]:
        assert entry["top_product_id"] in {"prod-a", "prod-b"}
        assert isinstance(entry["search_results"], list)
        assert "extra_features" in entry
        assert "members" in entry
        assert "shops" in entry
        assert "cities" in entry
        assert "summary" in entry

    prod_a_summary = next(
        item["summary"]
        for item in comparison_debug["products"]
        if item["top_product_id"] == "prod-a"
    )
    prod_b_summary = next(
        item["summary"]
        for item in comparison_debug["products"]
        if item["top_product_id"] == "prod-b"
    )

    assert prod_a_summary["unique_shop_count"] == 2
    assert prod_b_summary["unique_shop_count"] == 3

    mashhad_stats = prod_b_summary["city_stats"].get("مشهد")
    assert mashhad_stats is not None
    assert mashhad_stats["average_price"] == 1375000
