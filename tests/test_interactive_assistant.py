from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest

from app.services import interactive_assistant
from app.services.interactive_assistant import ConversationState, InteractiveShoppingAgent


class FakeElasticsearch:
    def __init__(self, products: List[Dict[str, Any]]):
        self.products = products

    def search(self, index: str, body: Dict[str, Any]) -> Dict[str, Any]:
        if index != "products_embeddings":
            return {"hits": {"hits": []}}

        must_clauses = body.get("query", {}).get("bool", {}).get("must", [])
        matches: List[Dict[str, Any]] = []
        for product in self.products:
            if self._matches(product, must_clauses):
                matches.append({"_id": product["product_id"], "_source": product})
        return {"hits": {"hits": matches}}

    def _matches(self, product: Dict[str, Any], clauses: List[Dict[str, Any]]) -> bool:
        for clause in clauses:
            if "term" in clause:
                if not self._match_term(product, clause["term"]):
                    return False
            elif "match" in clause:
                if not self._match_match(product, clause["match"]):
                    return False
            elif "range" in clause:
                if not self._match_range(product, clause["range"]):
                    return False
            elif "bool" in clause:
                should = clause["bool"].get("should", [])
                if not any(self._matches(product, [entry]) for entry in should):
                    return False
        return True

    def _match_term(self, product: Dict[str, Any], term_clause: Dict[str, Any]) -> bool:
        field, expected = next(iter(term_clause.items()))
        value = self._resolve_field(product, field)
        if isinstance(value, list):
            return str(expected) in [str(item) for item in value]
        return str(value) == str(expected)

    def _match_match(self, product: Dict[str, Any], match_clause: Dict[str, Any]) -> bool:
        field, expected = next(iter(match_clause.items()))
        value = self._resolve_field(product, field)
        if value is None:
            return False
        if isinstance(value, list):
            haystack = " ".join(str(item) for item in value)
        else:
            haystack = str(value)
        return str(expected) in haystack

    def _match_range(self, product: Dict[str, Any], range_clause: Dict[str, Any]) -> bool:
        field, bounds = next(iter(range_clause.items()))
        value = self._resolve_field(product, field)
        try:
            numeric_value = float(str(value).replace(",", ""))
        except (TypeError, ValueError):
            return False
        gte = bounds.get("gte")
        lte = bounds.get("lte")
        if gte is not None and numeric_value < float(gte):
            return False
        if lte is not None and numeric_value > float(lte):
            return False
        return True

    def _resolve_field(self, product: Dict[str, Any], field: str) -> Any:
        parts = [part for part in field.split(".") if part != "keyword"]
        current: Any = product
        for part in parts:
            if isinstance(current, dict):
                current = current.get(part)
            else:
                return None
        return current


class DummyFeatureAgent:
    def get_members_data(self, member_keys: List[str]) -> List[Dict[str, Any]]:
        lookup = {
            "member-1": {"random_key": "member-1", "shop_id": "shop-1", "price": 5200000},
            "member-2": {"random_key": "member-2", "shop_id": "shop-2", "price": 6100000},
        }
        return [lookup[key] for key in member_keys if key in lookup]

    def get_shops_lookup(self, shop_ids: List[str]) -> Dict[str, Dict[str, Any]]:
        return {
            "shop-1": {"score": 4.7, "has_warranty": True},
            "shop-2": {"score": 4.0, "has_warranty": False},
        }


class PreferenceExtractionStub:
    def __init__(self):
        self.chat = SimpleNamespace(completions=self)
        self.digit_map = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")

    def create(self, model: str, messages: List[Dict[str, Any]], temperature: float):
        prompt = messages[0]["content"]
        if "Return JSON with this exact shape" not in prompt:
            raise AssertionError("Unexpected prompt passed to preference stub")

        user_line_identifier = "User reply: \""
        start = prompt.find(user_line_identifier)
        end = prompt.find("\"", start + len(user_line_identifier)) if start >= 0 else -1
        user_reply = ""
        if start >= 0 and end >= 0:
            user_reply = prompt[start + len(user_line_identifier) : end]
        normalized_reply = user_reply.translate(self.digit_map)

        preferences: Dict[str, str] = {}
        if "33" in normalized_reply or "۳۳" in user_reply:
            preferences["capacity"] = "33 فوت"
        if "نقره" in user_reply or "سفید" in user_reply:
            preferences["color"] = "نقره‌ای یا سفید"

        payload = {
            "preferences": preferences,
            "needs_clarification": False,
            "clarifying_question": None,
        }
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=json.dumps(payload, ensure_ascii=False))
                )
            ]
        )


@pytest.fixture()
def fridge_products() -> List[Dict[str, Any]]:
    return [
        {
            "product_id": "prod-1",
            "category_id": 208,
            "members": ["member-1"],
            "extra_features": {
                "capacity": "33 فوت",
                "color": "نقره ای",
                "brand": "اسنوا",
                "ice_dispenser": "manual",
            },
        },
        {
            "product_id": "prod-2",
            "category_id": 208,
            "members": ["member-2"],
            "extra_features": {
                "capacity": "32 فوت",
                "color": "مشکی",
                "ice_dispenser": "semi automatic",
            },
        },
        {
            "product_id": "prod-3",
            "category_id": 208,
            "members": ["member-3"],
            "extra_features": {
                "capacity": "28 فوت",
                "color": "طلایی",
                "ice_dispenser": "automatic",
            },
        },
        {
            "product_id": "prod-4",
            "category_id": 208,
            "members": ["member-4"],
            "extra_features": {
                "capacity": "31 فوت",
                "color": "سفید",
                "ice_dispenser": "semi automatic",
            },
        },
        {
            "product_id": "prod-5",
            "category_id": 208,
            "members": ["member-5"],
            "extra_features": {
                "capacity": "29 فوت",
                "color": "دودی",
                "ice_dispenser": "",
            },
        },
    ]


class DummySearchAgent:
    digit_map = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")

    def __init__(self, es_client):
        self.es_client = es_client
        self.openai_client = None

    def _convert_persian_digits(self, text: str) -> str:
        return text.translate(self.digit_map)


@pytest.fixture()
def interactive_agent(monkeypatch, fridge_products):
    agent = InteractiveShoppingAgent.__new__(InteractiveShoppingAgent)
    fake_es = FakeElasticsearch(fridge_products)
    agent.search_agent = DummySearchAgent(fake_es)
    agent.feature_agent = DummyFeatureAgent()
    agent.es_client = fake_es
    agent.openai_client = PreferenceExtractionStub()
    agent.categories_index = "categories"
    agent.products_index = "products_embeddings"
    agent._states = {}
    agent.debug_mode = True

    def safe_analyze(_: str) -> Dict[str, Any]:
        return {
            "cleaned_query": "یخچال ساید",
            "contains_product_code": False,
            "asked_extra_features": False,
            "compares_products": False,
            "compared_products": [],
        }

    def detect_category(_: str) -> Dict[str, Any]:
        return {
            "category_id": 208,
            "category_name": "یخچال فریزر ساید بای ساید",
            "confidence": 0.9,
        }

    def prioritize_features(*_args, **_kwargs) -> Dict[str, Any]:
        return {
            "prioritized_features": [
                {"feature_key": "capacity", "question_template": "ظرفیت مدنظر شما چقدر است؟"},
                {"feature_key": "color", "question_template": "چه رنگی را دوست دارید؟"},
                {"feature_key": "price_range", "question_template": "چه بازه قیمتی در نظر دارید؟"},
            ],
            "user_constraints": {},
        }

    def load_products(_: int) -> List[Dict[str, Any]]:
        return fridge_products

    monkeypatch.setattr(agent, "_safe_analyze_query", safe_analyze)
    monkeypatch.setattr(agent, "_detect_category", detect_category)
    monkeypatch.setattr(agent, "_prioritize_features", prioritize_features)
    monkeypatch.setattr(agent, "_load_products_for_category", load_products)

    recorded_filters: List[Dict[str, Any]] = []
    original_filter = agent._filter_products_by_preferences

    def tracking_filter(
        category_id: int, preferences: Dict[str, str], products: List[Dict[str, Any]] = None
    ):
        result = original_filter(category_id, preferences, products)
        recorded_filters.append(
            {
                "category_id": category_id,
                "preferences": dict(preferences),
                "matched_ids": [item["product_id"] for item in result],
            }
        )
        return result

    monkeypatch.setattr(agent, "_filter_products_by_preferences", tracking_filter)
    agent._recorded_filters = recorded_filters

    # Force question generator to rely on templates without OpenAI completions
    def generate_question(state: ConversationState) -> str:
        refreshed = agent._filter_products_by_preferences(state.category_id, state.collected_preferences)
        if refreshed:
            state.set_candidates(refreshed)
        next_feature = state.prioritized_features[0]["feature_key"]
        if state.collected_preferences.get(next_feature):
            next_feature = state.prioritized_features[1]["feature_key"]
        template = next(
            (item["question_template"] for item in state.prioritized_features if item["feature_key"] == next_feature),
            None,
        )
        state.set_last_question_feature(next_feature)
        return template or f"در مورد ویژگی {next_feature} چه ترجیحی دارید؟"

    monkeypatch.setattr(agent, "_generate_next_question", generate_question)

    return agent


def test_split_multi_values_handles_connectors(interactive_agent):
    values = interactive_agent._split_multi_values("نقره‌ای یا سفید و مشکی")
    normalized = [interactive_agent._normalize_text_token(value) for value in values]
    assert normalized == ["نقره ای", "سفید", "مشکی"]


def test_filter_products_accepts_multiple_color_options(interactive_agent, fridge_products):
    preferences = {"capacity": "33 فوت", "color": "نقره‌ای یا سفید"}
    matches = interactive_agent._filter_products_by_preferences(208, preferences)
    ids = {product["product_id"] for product in matches}
    assert "prod-1" in ids or "prod-4" in ids


def test_filter_products_respects_ice_dispenser_synonyms(interactive_agent, fridge_products):
    preferences = {"capacity": "33 فوت", "ice_dispenser": "یخ ساز دستی"}
    matches = interactive_agent._filter_products_by_preferences(208, preferences, fridge_products)
    ids = {product["product_id"] for product in matches}
    assert ids == {"prod-1"}


def test_interactive_flow_returns_member_key(interactive_agent):
    chat_id = "integration-fridge"
    initial = "سلام! من دنبال یک یخچال فریزر ساید بای ساید هستم."
    follow_up = (
        "ممنون از پیشنهادتون. ظرفیت حدود ۳۳ فوت باشه و رنگ‌های نقره‌ای یا سفید رو ترجیح می‌دم."
    )

    first_response = interactive_agent.handle_conversation_turn(chat_id, initial, [])
    assert first_response["message"]
    assert first_response["member_random_keys"] is None

    second_response = interactive_agent.handle_conversation_turn(chat_id, follow_up, [])
    calls = interactive_agent._recorded_filters
    assert calls and calls[-1]["matched_ids"] == ["prod-1"], calls
    state = interactive_agent._states.get(chat_id)
    assert state is None, {
        "response": second_response,
        "filter_calls": calls,
    }
    assert second_response["member_random_keys"] == ["member-1"], second_response
    assert "base_random_keys" not in second_response
    assert "message" not in second_response
