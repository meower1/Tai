from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from elasticsearch import Elasticsearch
import openai

from app.services.product_qna import get_feature_agent, ProductFeatureAgent
from app.services.product_search import get_search_agent, SearchAgent

load_dotenv()

logger = logging.getLogger(__name__)


FEATURE_SYNONYMS: Dict[str, List[str]] = {
    "color": ["رنگ", "طوسی", "سفید", "مشکی", "نقره ای", "طلایی", "رزگلد"],
    "capacity": ["ظرفیت", "فوت", "لیتر", "گنجایش", "لتر"],
    "size": ["سایز", "ابعاد", "اندازه", "طول", "عرض", "ارتفاع"],
    "price_range": ["قیمت", "بودجه", "هزینه", "تومان", "ریال"],
    "brand": ["برند", "مارک", "سری"],
    "material": ["جنس", "متریال", "ساخته شده"],
    "shop_score": ["امتیاز فروشنده", "رضایت", "اعتبار"],
    "city": ["شهر", "منطقه", "ارسال", "تحویل"],
    "warranty": ["گارانتی", "ضمانت", "خدمات"],
    "fan_type": ["فن", "باد", "هوا", "بدون فن"],
    "power_consumption": ["توان", "وات", "مصرف", "قدرت"],
    "delivery": ["ارسال", "پست", "تحویل"],
}

BOOLEAN_POSITIVE = {"yes", "positive"}
BOOLEAN_NEGATIVE = {"no", "negative"}

BOOLEAN_SYNONYMS: Dict[str, List[str]] = {
    "yes": [
        "بله",
        "بلی",
        "آره",
        "اره",
        "دارم",
        "دارد",
        "دارای",
        "میخوام",
        "می خواهم",
        "می‌خوام",
        "می‌خواهم",
        "بله حتما",
        "yes",
        "ok",
    ],
    "no": [
        "خیر",
        "نه",
        "نخیر",
        "ندارد",
        "ندارم",
        "بدون",
        "لازم نیست",
        "نیست",
        "no",
        "never",
    ],
}

PERSIAN_DIGIT_MAP = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")

FEATURE_VALUE_SYNONYMS: Dict[str, Dict[str, List[str]]] = {
    "ice_dispenser": {
        "manual": [
            "دستی",
            "یخ ساز دستی",
            "یخ‌ساز دستی",
            "manual",
        ],
        "semi automatic": [
            "نیمه اتوماتیک",
            "نیمه‌اتوماتیک",
            "semi automatic",
            "semi-automatic",
        ],
        "automatic": [
            "اتوماتیک",
            "خودکار",
            "automatic",
        ],
        "none": [
            "بدون یخ ساز",
            "بدون یخساز",
            "بدون",
            "ندارد",
            "هیچ",
            "none",
            "no",
            "",
        ],
    },
    "color": {
        "نقره ای": ["نقره‌ای", "سیلور", "silver"],
        "سفید": ["white"],
        "مشکی": ["black"],
        "طلایی": ["gold", "طلایی"],
    },
}


@dataclass
class ConversationState:
    """In-memory tracker for an interactive shopping conversation."""

    chat_id: str
    category_id: Optional[int] = None
    category_name: Optional[str] = None
    turn_count: int = 0
    max_turns: int = 5
    collected_preferences: Dict[str, str] = field(default_factory=dict)
    prioritized_features: List[Dict[str, Any]] = field(default_factory=list)
    current_candidates: List[Dict[str, Any]] = field(default_factory=list)
    last_question_feature: Optional[str] = None
    is_active: bool = True

    def add_preference(self, feature_key: str, value: str) -> None:
        self.collected_preferences[feature_key] = value

    def increment_turn(self) -> None:
        self.turn_count += 1

    def should_conclude(self) -> bool:
        return self.turn_count >= self.max_turns or len(self.current_candidates) <= 1

    def set_candidates(self, candidates: List[Dict[str, Any]]) -> None:
        self.current_candidates = candidates

    def set_last_question_feature(self, feature_key: Optional[str]) -> None:
        self.last_question_feature = feature_key

    def reset(self) -> None:
        self.category_id = None
        self.category_name = None
        self.turn_count = 0
        self.collected_preferences.clear()
        self.prioritized_features = []
        self.current_candidates = []
        self.last_question_feature = None
        self.is_active = False


class InteractiveShoppingAgent:
    """Handles multi-turn conversations to locate specific shop offers."""

    def __init__(self) -> None:
        self.search_agent: SearchAgent = get_search_agent()
        self.feature_agent: ProductFeatureAgent = get_feature_agent()

        self.es_client: Optional[Elasticsearch] = self.search_agent.es_client
        self.openai_client: Optional[openai.OpenAI] = self.search_agent.openai_client

        self.categories_index = os.getenv("ELASTICSEARCH_CATEGORIES_INDEX", "categories")
        self.products_index = os.getenv("ELASTICSEARCH_INDEX", "products_embeddings")

        self._states: Dict[str, ConversationState] = {}
        self.debug_mode = os.getenv("DEBUG", "false").lower() in ("true", "1", "yes", "on")

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------
    def is_ready(self) -> bool:
        return self.es_client is not None and self.openai_client is not None

    def has_active_state(self, chat_id: str) -> bool:
        state = self._states.get(chat_id)
        return bool(state and state.is_active)

    def needs_interactive_assistance(self, query: str) -> bool:
        """Detect if the query is too vague for direct product mapping."""

        cleaned_query = query.strip()
        if not cleaned_query:
            return False

        analysis = self._safe_analyze_query(cleaned_query)

        if "interactive_question" in analysis:
            interactive_flag = bool(analysis.get("interactive_question"))
            if self.debug_mode:
                logger.debug(
                    "Interactive detection analysis | query='%s' | cleaned='%s' | interactive_question=%s",
                    query,
                    analysis.get("cleaned_query"),
                    interactive_flag,
                )

            if interactive_flag:
                logger.info(
                    "Interactive scenario detected; switching to interactive assistant flow"
                )
                return True
            return False

        if self.debug_mode:
            logger.debug(
                "Interactive detection analysis | query='%s' | cleaned='%s' | interactive_question=%s",
                query,
                analysis.get("cleaned_query"),
                None,
            )

        if analysis.get("contains_product_code"):
            return False

        normalized_query = analysis.get("cleaned_query", cleaned_query)
        if self._looks_specific_query(normalized_query):
            return False

        general_markers = (
            "دنبال",
            "کمکم",
            "می خوام",
            "میخوام",
            "می‌خوام",
            "پیشنهاد",
            "فروشنده",
            "بهترین",
            "چه گزینه",
            "کمکم",
            "نیاز دارم",
        )
        marker_count = sum(1 for marker in general_markers if marker in normalized_query)

        if marker_count >= 2:
            return True

        if len(normalized_query.split()) >= 6:
            return True

        if self.openai_client:
            prompt = self._build_interactive_detection_prompt(query, normalized_query)
            try:
                response = self.openai_client.chat.completions.create(
                    model="gpt-4.1-mini",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                )
                payload = json.loads(response.choices[0].message.content.strip())
                return bool(payload.get("needs_interactive", False))
            except Exception as exc:
                logger.warning("Interactive detection fallback due to error: %s", exc)

        return False

    def handle_conversation_turn(
        self,
        chat_id: str,
        user_message: str,
        conversation_history: Optional[List[Dict[str, Any]]],
    ) -> Dict[str, Any]:
        state = self._states.get(chat_id)

        if state is None or not state.is_active:
            state = ConversationState(chat_id=chat_id)
            self._states[chat_id] = state
            result = self._initialize_conversation(state, user_message)
            if self.debug_mode and isinstance(result, dict) and "debug_info" in result:
                return result
            return self._with_debug(result, state=state, stage="initialize")

        clarification = self._process_user_response(state, user_message)
        if clarification:
            response = {
                "message": clarification,
                "base_random_keys": None,
                "member_random_keys": None,
            }
            return self._with_debug(response, state=state, stage="clarify")

        state.increment_turn()

        if state.should_conclude():
            result = self._finalize_conversation(state)
            self._states.pop(chat_id, None)
            return result

        next_question = self._generate_next_question(state)
        if not next_question:
            result = self._finalize_conversation(state)
            self._states.pop(chat_id, None)
            return result

        response = {
            "message": next_question,
            "base_random_keys": None,
            "member_random_keys": None,
        }
        return self._with_debug(response, state=state, stage="ask_next_question")

    # ------------------------------------------------------------------
    # Conversation lifecycle helpers
    # ------------------------------------------------------------------
    def _initialize_conversation(
        self, state: ConversationState, user_message: str
    ) -> Dict[str, Any]:
        analysis = self._safe_analyze_query(user_message)
        cleaned_query = analysis.get("cleaned_query", user_message)

        category = self._detect_category(cleaned_query)
        if not category:
            state.reset()
            return {
                "message": "متاسفم، نتوانستم دسته‌بندی مناسب را پیدا کنم.",
                "base_random_keys": None,
                "member_random_keys": None,
            }

        state.category_id = category["category_id"]
        state.category_name = category.get("category_name")

        products = self._load_products_for_category(state.category_id)
        state.set_candidates(products)
        if self.debug_mode:
            logger.debug(
                "Loaded %d products for category %s",
                len(products),
                state.category_id,
            )

        feature_stats = self._extract_feature_stats(products)
        prioritized = self._prioritize_features(
            original_query=user_message,
            category_name=state.category_name,
            feature_stats=feature_stats,
        )

        state.prioritized_features = prioritized.get("prioritized_features", [])

        user_constraints = prioritized.get("user_constraints", {})
        for key, value in user_constraints.items():
            if isinstance(value, str) and value.strip():
                state.add_preference(key, value.strip())
        if self.debug_mode:
            logger.debug(
                "Initial prioritized features: %s | user constraints: %s",
                state.prioritized_features,
                user_constraints,
            )

        filtered = self._filter_products_by_preferences(
            state.category_id,
            state.collected_preferences,
            products,
        )
        state.set_candidates(filtered or products)

        if state.should_conclude():
            result = self._finalize_conversation(state)
            self._states.pop(state.chat_id, None)
            return result

        next_question = self._generate_next_question(state)
        if not next_question:
            result = self._finalize_conversation(state)
            self._states.pop(state.chat_id, None)
            return result

        return {
            "message": next_question,
            "base_random_keys": None,
            "member_random_keys": None,
        }

    def _finalize_conversation(self, state: ConversationState) -> Dict[str, Any]:
        member_key = self._select_final_product(state)
        debug_snapshot = self._collect_debug_snapshot(state, stage="finalize")
        state.reset()

        if not member_key:
            response: Dict[str, Any] = {"member_random_keys": None}
            return self._with_debug(response, snapshot=debug_snapshot)

        response = {"member_random_keys": [member_key]}
        return self._with_debug(response, snapshot=debug_snapshot)

    # ------------------------------------------------------------------
    # Category detection & feature analysis
    # ------------------------------------------------------------------
    def _safe_analyze_query(self, query: str) -> Dict[str, Any]:
        try:
            return self.search_agent._analyze_query(query)
        except Exception as exc:
            logger.error("Failed to analyze query: %s", exc)
            return {
                "cleaned_query": query.strip(),
                "contains_product_code": False,
                "asked_extra_features": False,
                "interactive_question": False,
            }

    def _detect_category(self, cleaned_query: str) -> Optional[Dict[str, Any]]:
        if not self.es_client:
            return None

        search_body = {
            "size": 10,
            "query": {
                "multi_match": {
                    "query": cleaned_query,
                    "fields": ["title^3", "title.keyword^5"],
                    "type": "best_fields",
                    "fuzziness": "AUTO",
                }
            },
        }

        try:
            response = self.es_client.search(index=self.categories_index, body=search_body)
        except Exception as exc:
            logger.error("Category search failed: %s", exc)
            return None

        hits = response.get("hits", {}).get("hits", [])
        if not hits:
            return None

        candidates = []
        for hit in hits:
            source = hit.get("_source", {})
            if not source:
                continue
            raw_id = source.get("id")
            try:
                category_id = int(raw_id)
            except (TypeError, ValueError):
                logger.debug("Skipping category without valid id: %s", raw_id)
                continue
            candidates.append(
                {
                    "category_id": category_id,
                    "title": source.get("title"),
                    "score": hit.get("_score", 0),
                }
            )

        if not candidates:
            return None

        if not self.openai_client:
            top = max(candidates, key=lambda item: item.get("score", 0))
            return {
                "category_id": int(top["category_id"]),
                "category_name": top.get("title"),
            }

        prompt = self._build_category_prompt(cleaned_query, candidates)
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4.1-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
            )
            payload = json.loads(response.choices[0].message.content.strip())
            category_id = payload.get("category_id")
            confidence = payload.get("confidence", 0)
        except Exception as exc:
            logger.error("Category selection via AI failed: %s", exc)
            top = max(candidates, key=lambda item: item.get("score", 0))
            category_id = top.get("category_id")
            confidence = 0.0

        if category_id is None:
            top = max(candidates, key=lambda item: item.get("score", 0))
            category_id = top.get("category_id")
            confidence = 0.0

        try:
            category_id_int = int(category_id)
        except (TypeError, ValueError):
            logger.warning("Invalid category id returned: %s", category_id)
            top = max(candidates, key=lambda item: item.get("score", 0))
            category_id_int = int(top.get("category_id"))

        category_name = next(
            (
                item.get("title")
                for item in candidates
                if item.get("category_id") == category_id_int
            ),
            candidates[0].get("title"),
        )

        return {
            "category_id": category_id_int,
            "category_name": category_name,
            "confidence": confidence,
        }

    def _load_products_for_category(self, category_id: int) -> List[Dict[str, Any]]:
        if not self.es_client:
            return []

        search_body = {
            "size": 1000,
            "query": {"term": {"category_id": category_id}},
        }

        try:
            result = self.es_client.search(index=self.products_index, body=search_body)
        except Exception as exc:
            logger.error("Failed to load products for category %s: %s", category_id, exc)
            return []

        hits = result.get("hits", {}).get("hits", [])
        products: List[Dict[str, Any]] = []
        for hit in hits:
            source = hit.get("_source", {})
            if not source:
                continue
            source.setdefault("product_id", hit.get("_id"))
            products.append(source)
        return products

    def _extract_feature_stats(self, products: List[Dict[str, Any]]) -> Dict[str, int]:
        feature_counts: Dict[str, int] = {}
        for product in products:
            extra = product.get("extra_features")
            if isinstance(extra, str):
                try:
                    extra = json.loads(extra)
                except (TypeError, json.JSONDecodeError):
                    extra = None
            if not isinstance(extra, dict):
                continue
            for key in extra.keys():
                feature_counts[key] = feature_counts.get(key, 0) + 1
        return dict(sorted(feature_counts.items(), key=lambda item: item[1], reverse=True))

    def _prioritize_features(
        self,
        original_query: str,
        category_name: Optional[str],
        feature_stats: Dict[str, int],
    ) -> Dict[str, Any]:
        if not self.openai_client or not feature_stats:
            return {
                "prioritized_features": self._fallback_prioritized_features(feature_stats),
                "user_constraints": {},
            }

        prompt = self._build_feature_prompt(original_query, category_name, feature_stats)
        try:
            response = self.openai_client.chat.completions.create(
                model="gpt-4.1-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
            )
            payload = json.loads(response.choices[0].message.content.strip())
            prioritized = payload.get("prioritized_features")
            constraints = payload.get("user_constraints", {})
        except Exception as exc:
            logger.error("Feature prioritization failed: %s", exc)
            prioritized = None
            constraints = {}

        if not isinstance(prioritized, list):
            prioritized = self._fallback_prioritized_features(feature_stats)

        return {
            "prioritized_features": prioritized,
            "user_constraints": constraints if isinstance(constraints, dict) else {},
        }

    def _fallback_prioritized_features(self, feature_stats: Dict[str, int]) -> List[Dict[str, str]]:
        prioritized: List[Dict[str, str]] = []
        for key in list(feature_stats.keys())[:5]:
            prioritized.append(
                {
                    "feature_key": key,
                    "question_template": f"برای ویژگی {key} چه ترجیحی دارید؟",
                }
            )
        return prioritized

    # ------------------------------------------------------------------
    # Question handling
    # ------------------------------------------------------------------
    def _generate_next_question(self, state: ConversationState) -> Optional[str]:
        candidates = self._filter_products_by_preferences(
            state.category_id or 0, state.collected_preferences, state.current_candidates
        )
        if candidates:
            state.set_candidates(candidates)

        if len(state.current_candidates) <= 3:
            return None

        next_feature = self._find_next_feature(state)
        if not next_feature:
            return None

        state.set_last_question_feature(next_feature)

        options = self._get_feature_options(state.current_candidates, next_feature)
        prompt = self._build_question_prompt(
            feature_key=next_feature,
            category_name=state.category_name,
            options=options,
            collected=state.collected_preferences,
        )

        if self.openai_client:
            try:
                response = self.openai_client.chat.completions.create(
                    model="gpt-4.1-mini",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.4,
                )
                question = response.choices[0].message.content.strip()
                if question:
                    return question
            except Exception as exc:
                logger.error("Question generation failed: %s", exc)

        template = self._get_question_template(state.prioritized_features, next_feature)
        return template or f"در مورد ویژگی {next_feature} چه ترجیحی دارید؟"

    def _find_next_feature(self, state: ConversationState) -> Optional[str]:
        asked_features = set(state.collected_preferences.keys())
        if state.last_question_feature:
            asked_features.add(state.last_question_feature)

        for item in state.prioritized_features:
            key = item.get("feature_key")
            if not key or key in asked_features:
                continue
            if self._should_skip_feature(state, key):
                continue
            values = self._get_feature_options(state.current_candidates, key)
            if len(values) > 1:
                return key
        return None

    def _get_feature_options(
        self, products: List[Dict[str, Any]], feature_key: str
    ) -> List[str]:
        options: List[str] = []
        for product in products:
            extra = product.get("extra_features")
            if isinstance(extra, str):
                try:
                    extra = json.loads(extra)
                except (TypeError, json.JSONDecodeError):
                    extra = None
            if not isinstance(extra, dict):
                continue
            value = extra.get(feature_key)
            if value is None:
                continue
            if isinstance(value, (list, tuple)):
                for item in value:
                    normalized = str(item).strip()
                    if normalized and normalized not in options:
                        options.append(normalized)
            else:
                normalized = str(value).strip()
                if normalized and normalized not in options:
                    options.append(normalized)
        return options[:6]

    def _get_question_template(
        self, prioritized_features: List[Dict[str, Any]], feature_key: str
    ) -> Optional[str]:
        for item in prioritized_features:
            if item.get("feature_key") == feature_key:
                template = item.get("question_template")
                if isinstance(template, str) and template.strip():
                    return template.strip()
        return None

    # ------------------------------------------------------------------
    # Preference extraction & filtering
    # ------------------------------------------------------------------
    def _process_user_response(self, state: ConversationState, user_response: str) -> Optional[str]:
        cleaned_response = user_response.strip()
        if not cleaned_response:
            return "لطفا کمی بیشتر درباره ترجیحاتتان توضیح دهید."

        catalog = self._build_feature_catalog(state)
        prompt = self._build_preference_prompt(
            user_response=cleaned_response,
            category_name=state.category_name,
            features_catalog=catalog,
            known_preferences=state.collected_preferences,
            last_feature=state.last_question_feature,
        )

        parsed_preferences: Dict[str, str] = {}
        needs_clarification = False
        clarifying_question: Optional[str] = None

        if self.openai_client:
            try:
                response = self.openai_client.chat.completions.create(
                    model="gpt-4.1-mini",
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                )
                payload = json.loads(response.choices[0].message.content.strip())
                extracted = payload.get("preferences", {})
                if isinstance(extracted, dict):
                    parsed_preferences = {
                        str(key): str(value)
                        for key, value in extracted.items()
                        if isinstance(key, str) and isinstance(value, (str, int, float))
                    }
                needs_clarification = bool(payload.get("needs_clarification", False))
                clarifying_question_raw = payload.get("clarifying_question")
                if isinstance(clarifying_question_raw, str) and clarifying_question_raw.strip():
                    clarifying_question = clarifying_question_raw.strip()
            except Exception as exc:
                logger.error("Preference extraction failed: %s", exc)

        allowed_keys = {
            str(item.get("feature_key")).strip()
            for item in catalog
            if item.get("feature_key")
        }

        if not parsed_preferences and state.last_question_feature:
            last_key = str(state.last_question_feature).strip()
            if last_key:
                allowed_keys.add(last_key)
                parsed_preferences[last_key] = cleaned_response

        effective_preferences: Dict[str, str] = {}
        for key, value in parsed_preferences.items():
            normalized_key = str(key).strip()
            if normalized_key not in allowed_keys:
                continue
            normalized_value = self._normalize_preference_value(value)
            if normalized_key == "price_range":
                normalized_value = self._standardize_range_expression(normalized_value)
            if not normalized_value:
                continue
            effective_preferences[normalized_key] = normalized_value

        if not effective_preferences:
            needs_clarification = True

        if needs_clarification:
            if clarifying_question:
                return clarifying_question
            return "متوجه منظورتان نشدم، لطفا دقیق‌تر توضیح دهید."

        if self.debug_mode:
            logger.debug(
                "Parsed preferences from response: %s",
                effective_preferences,
            )

        for key, value in effective_preferences.items():
            state.add_preference(key, value)

        refreshed = self._filter_products_by_preferences(
            state.category_id or 0,
            state.collected_preferences,
            state.current_candidates,
        )
        if refreshed:
            state.set_candidates(refreshed)
            if self.debug_mode:
                logger.debug(
                    "Candidates after applying preferences %s: %d",
                    state.collected_preferences,
                    len(state.current_candidates),
                )
        elif self.debug_mode:
            logger.debug(
                "No candidates matched current preferences %s; retaining previous list",
                state.collected_preferences,
            )

        state.set_last_question_feature(None)
        return None

    def _filter_products_by_preferences(
        self,
        category_id: int,
        preferences: Dict[str, str],
        products: Optional[List[Dict[str, Any]]] = None,
    ) -> List[Dict[str, Any]]:
        if not category_id:
            return []

        base_products = products or []
        if not base_products:
            base_products = self._load_products_for_category(category_id)

        local_filtered = self._apply_local_filters(base_products, preferences)
        if local_filtered:
            if self.debug_mode:
                logger.debug(
                    "Local filtering matched %d products for preferences %s",
                    len(local_filtered),
                    preferences,
                )
            return local_filtered

        if not self.es_client:
            return []

        must_clauses: List[Dict[str, Any]] = [{"term": {"category_id": category_id}}]

        for feature_key, user_value in preferences.items():
            if not user_value:
                continue
            if self._is_range_preference(user_value):
                range_bounds = self._parse_range(user_value)
                if range_bounds:
                    min_val, max_val = range_bounds
                    must_clauses.append(
                        {
                            "range": {
                                f"extra_features.{feature_key}": {
                                    "gte": min_val,
                                    "lte": max_val,
                                }
                            }
                        }
                    )
                continue

            options = self._split_multi_values(user_value)
            if not options:
                continue

            should_clauses: List[Dict[str, Any]] = []
            field_base = f"extra_features.{feature_key}"

            for option in options:
                alt_values = self._generate_alternative_values(feature_key, option)
                for alt in alt_values:
                    should_clauses.append({"term": {f"{field_base}.keyword": alt}})
                    should_clauses.append({"match": {field_base: alt}})

            if should_clauses:
                must_clauses.append(
                    {
                        "bool": {
                            "should": should_clauses,
                            "minimum_should_match": 1,
                        }
                    }
                )

        body = {
            "size": 50,
            "query": {"bool": {"must": must_clauses}},
        }

        if self.debug_mode:
            logger.debug("Filtering products with body: %s", body)

        try:
            result = self.es_client.search(index=self.products_index, body=body)
        except Exception as exc:
            logger.error("Error filtering products: %s", exc)
            return base_products

        hits = result.get("hits", {}).get("hits", [])
        products_from_es: List[Dict[str, Any]] = []
        for hit in hits:
            source = hit.get("_source", {})
            if not source:
                continue
            source.setdefault("product_id", hit.get("_id"))
            products_from_es.append(source)
        if self.debug_mode:
            logger.debug(
                "ES filtering returned %d products for preferences %s",
                len(products_from_es),
                preferences,
            )
        return products_from_es or base_products

    # ------------------------------------------------------------------
    # Final product selection
    # ------------------------------------------------------------------
    def _select_final_product(self, state: ConversationState) -> Optional[str]:
        candidates = state.current_candidates
        if not candidates:
            candidates = self._filter_products_by_preferences(
                state.category_id or 0,
                state.collected_preferences,
                state.current_candidates,
            )
            state.set_candidates(candidates)

        if not candidates:
            return None

        top_product = candidates[0]
        members = top_product.get("members")
        if isinstance(members, str):
            members_keys = [members]
        elif isinstance(members, list):
            members_keys = [key for key in members if isinstance(key, str)]
        else:
            members_keys = []

        if not members_keys:
            return None

        members_data = self.feature_agent.get_members_data(members_keys)
        best_member = self._select_best_member(members_data, state.collected_preferences)
        if not best_member:
            return None

        random_key = best_member.get("random_key") or best_member.get("member_random_key")
        return random_key if isinstance(random_key, str) else None

    def _select_best_member(
        self, members_data: List[Dict[str, Any]], user_preferences: Dict[str, str]
    ) -> Optional[Dict[str, Any]]:
        if not members_data:
            return None

        shop_ids = [str(member.get("shop_id")) for member in members_data if member.get("shop_id")]
        shops_lookup = self.feature_agent.get_shops_lookup(shop_ids)

        scored_members: List[Tuple[Dict[str, Any], float]] = []
        for member in members_data:
            score = 0.0
            shop_id = member.get("shop_id")
            shop_info = shops_lookup.get(str(shop_id), {})

            shop_score = shop_info.get("score")
            if isinstance(shop_score, (int, float)):
                score += float(shop_score) * 20

            if shop_info.get("has_warranty"):
                score += 50

            price = member.get("price")
            if price and "price_range" in user_preferences:
                if self._price_in_range(float(price), user_preferences["price_range"]):
                    score += 30
                else:
                    score -= 100

            scored_members.append((member, score))

        if not scored_members:
            return None

        scored_members.sort(key=lambda item: item[1], reverse=True)
        return scored_members[0][0]

    # ------------------------------------------------------------------
    # Utility helpers
    # ------------------------------------------------------------------
    def _build_feature_catalog(self, state: ConversationState) -> List[Dict[str, Any]]:
        catalog: List[Dict[str, Any]] = []
        seen: set[str] = set()

        for item in state.prioritized_features:
            key = str(item.get("feature_key", "")).strip()
            if not key or key in seen:
                continue
            catalog.append(
                {
                    "feature_key": key,
                    "question_template": item.get("question_template"),
                    "synonyms": FEATURE_SYNONYMS.get(key, []),
                }
            )
            seen.add(key)

        for key, synonyms in FEATURE_SYNONYMS.items():
            if key in seen:
                continue
            catalog.append(
                {
                    "feature_key": key,
                    "question_template": None,
                    "synonyms": synonyms,
                }
            )
            seen.add(key)

        return catalog

    def _normalize_preference_value(self, value: str) -> str:
        if value is None:
            return ""
        cleaned = self.search_agent._convert_persian_digits(str(value).strip())
        return cleaned

    def _normalize_text_token(self, value: str) -> str:
        token = self._normalize_preference_value(value)
        replacements = {
            "ي": "ی",
            "ك": "ک",
            "‌": " ",
        }
        for src, dst in replacements.items():
            token = token.replace(src, dst)
        while "  " in token:
            token = token.replace("  ", " ")
        return token.strip().lower()

    def _token_to_number(self, token: str) -> Optional[float]:
        if not token:
            return None
        converted = self._normalize_preference_value(token)
        cleaned_chars: List[str] = []
        decimal_added = False
        for ch in converted:
            if ch.isdigit():
                cleaned_chars.append(ch)
            elif ch in {".", "٫"}:
                if not decimal_added:
                    cleaned_chars.append(".")
                    decimal_added = True
            elif ch in {",", "٬", "_", " "}:
                continue
        if not cleaned_chars:
            return None
        try:
            return float("".join(cleaned_chars))
        except ValueError:
            return None

    def _standardize_range_expression(self, value: str) -> str:
        normalized = value.replace("الی", "-").replace("تا", "-")
        normalized = normalized.replace("..", "-").replace("—", "-")
        return normalized

    def _split_multi_values(self, value: str) -> List[str]:
        normalized = self._normalize_text_token(value)
        if not normalized:
            return []

        temp = normalized
        for separator in (",", "،", ";", "؛", "/", "|"):
            temp = temp.replace(separator, " ")

        words = temp.split()
        connectors = {"یا", "و", "and", "or"}
        parts: List[str] = []
        current: List[str] = []

        for word in words:
            if word in connectors:
                if current:
                    segment = " ".join(current).strip()
                    if segment:
                        parts.append(segment)
                    current = []
            else:
                current.append(word)

        if current:
            segment = " ".join(current).strip()
            if segment:
                parts.append(segment)

        if not parts:
            trimmed = normalized.strip()
            return [trimmed] if trimmed else []

        unique_parts: List[str] = []
        for item in parts:
            if item and item not in unique_parts:
                unique_parts.append(item)
        return unique_parts

    def _generate_alternative_values(self, feature_key: str, value: str) -> List[str]:
        candidates: List[str] = []
        base = value.strip()
        if base:
            candidates.append(base)

        # Remove common unit suffixes to add numeric-only variants
        for unit in ("فوت", "لیتر", "لتر", "وات", "W", "w"):
            if base.endswith(unit):
                without_unit = base[: -len(unit)].strip()
                if without_unit and without_unit not in candidates:
                    candidates.append(without_unit)

        numeric_value = self._token_to_number(base)
        if numeric_value is not None:
            if float(numeric_value).is_integer():
                number_token = str(int(numeric_value))
            else:
                number_token = str(numeric_value)
            if number_token not in candidates:
                candidates.append(number_token)
            if feature_key == "capacity":
                composite = f"{number_token} فوت"
                if composite not in candidates:
                    candidates.append(composite)
                compact = f"{number_token}فوت"
                if compact not in candidates:
                    candidates.append(compact)

        for candidate in list(candidates):
            persian_variant = candidate.translate(PERSIAN_DIGIT_MAP)
            if persian_variant and persian_variant not in candidates:
                candidates.append(persian_variant)

        normalized_candidates: List[str] = []
        for candidate in candidates:
            norm = self._normalize_text_token(candidate)
            if norm and norm not in normalized_candidates:
                normalized_candidates.append(norm)

        canonical_value = self._canonical_feature_value(feature_key, value)
        if canonical_value:
            canonical_raw = self._find_canonical_raw_value(feature_key, canonical_value)
            if canonical_raw and canonical_raw not in normalized_candidates:
                normalized_candidates.append(self._normalize_text_token(canonical_raw))
            synonyms_map = FEATURE_VALUE_SYNONYMS.get(feature_key, {})
            if canonical_raw and canonical_raw in synonyms_map:
                for synonym in synonyms_map[canonical_raw]:
                    norm_syn = self._normalize_text_token(synonym)
                    if norm_syn and norm_syn not in normalized_candidates:
                        normalized_candidates.append(norm_syn)

        return normalized_candidates

    def _apply_local_filters(
        self, products: List[Dict[str, Any]], preferences: Dict[str, str]
    ) -> List[Dict[str, Any]]:
        if not preferences:
            return list(products)

        filtered: List[Dict[str, Any]] = []
        for product in products:
            extras = self._ensure_extra_features_dict(product)
            match = True
            for feature_key, user_value in preferences.items():
                if not user_value:
                    continue
                if not self._match_preference(extras, feature_key, user_value):
                    match = False
                    break
            if match:
                filtered.append(product)
        return filtered

    def _ensure_extra_features_dict(self, product: Dict[str, Any]) -> Dict[str, Any]:
        extras = product.get("extra_features")
        if isinstance(extras, str):
            try:
                extras = json.loads(extras)
            except (TypeError, ValueError):
                extras = {}
        if not isinstance(extras, dict):
            extras = {}
        return extras

    @staticmethod
    def _normalize_members(members: Any) -> List[str]:
        if isinstance(members, list):
            return [str(item) for item in members if item is not None]
        if isinstance(members, str):
            return [members]
        if members is None:
            return []
        try:
            return [str(members)]
        except Exception:
            return []

    def _match_preference(
        self, extras: Dict[str, Any], feature_key: str, user_value: str
    ) -> bool:
        if feature_key not in extras:
            return False

        value = extras.get(feature_key)
        if self._is_range_preference(user_value):
            numeric_bounds = self._parse_range(user_value)
            if numeric_bounds is None:
                return False
            min_val, max_val = numeric_bounds
            try:
                numeric_value = float(
                    str(self._normalize_preference_value(value)).replace(",", "")
                )
            except (TypeError, ValueError):
                return False
            return min_val <= numeric_value <= max_val

        user_options = self._split_multi_values(user_value)
        if not user_options:
            user_options = [user_value]

        product_tokens: List[str]
        if isinstance(value, (list, tuple)):
            product_tokens = [self._normalize_text_token(str(item)) for item in value]
        else:
            product_tokens = [self._normalize_text_token(str(value))]

        product_boolean = self._canonical_boolean(" ".join(product_tokens))

        for option in user_options:
            option_alternatives = self._generate_alternative_values(feature_key, option)
            option_alternatives.append(option)
            for alt in option_alternatives:
                normalized_alt = self._normalize_text_token(alt)
                if not normalized_alt:
                    continue

                alt_boolean = self._canonical_boolean(normalized_alt)
                if alt_boolean and product_boolean:
                    if alt_boolean == product_boolean:
                        return True
                    continue

                canonical_alt = self._canonical_feature_value(feature_key, normalized_alt)

                for token in product_tokens:
                    if not token:
                        continue
                    canonical_token = self._canonical_feature_value(feature_key, token)
                    if canonical_alt and canonical_token and canonical_alt == canonical_token:
                        return True
                    if normalized_alt == token:
                        return True
                    if normalized_alt in token or token in normalized_alt:
                        return True
        return False

    def _canonical_boolean(self, value: str) -> Optional[str]:
        lowered = value.lower().strip()
        for canon, synonyms in BOOLEAN_SYNONYMS.items():
            for synonym in synonyms:
                normalized_synonym = self._normalize_text_token(synonym)
                if not normalized_synonym:
                    continue
                if normalized_synonym == lowered:
                    return canon
                if normalized_synonym in lowered:
                    return canon
        return None

    def _should_skip_feature(self, state: ConversationState, feature_key: str) -> bool:
        if feature_key == "ice_dispenser":
            home_bar_pref = state.collected_preferences.get("home_bar")
            if home_bar_pref:
                canonical = self._canonical_boolean(
                    self._normalize_text_token(home_bar_pref)
                )
                if canonical == "no":
                    return True
        return False

    def _canonical_feature_value(self, feature_key: str, raw_value: str) -> Optional[str]:
        mapping = FEATURE_VALUE_SYNONYMS.get(feature_key)
        if not mapping:
            return None
        normalized_value = self._normalize_text_token(raw_value)
        for canonical_raw, synonyms in mapping.items():
            canonical_norm = self._normalize_text_token(canonical_raw)
            if normalized_value == canonical_norm:
                return canonical_norm
            for synonym in synonyms:
                if normalized_value == self._normalize_text_token(synonym):
                    return canonical_norm
        return None

    def _find_canonical_raw_value(self, feature_key: str, canonical_norm: str) -> Optional[str]:
        mapping = FEATURE_VALUE_SYNONYMS.get(feature_key)
        if not mapping:
            return None
        for canonical_raw in mapping.keys():
            if self._normalize_text_token(canonical_raw) == canonical_norm:
                return canonical_raw
        return None

    def _looks_specific_query(self, query: str) -> bool:
        lowered = query.lower()
        for keyword in ("مدل", "کد", "شناسه"):
            if keyword in lowered:
                return True

        tokens = query.replace("،", " ").replace(",", " ").split()
        for token in tokens:
            normalized = self._normalize_preference_value(token)
            if normalized.isdigit() and len(normalized) >= 3:
                return True
            has_alpha = any(ch.isalpha() for ch in normalized)
            has_digit = any(ch.isdigit() for ch in normalized)
            if has_alpha and has_digit and len(normalized) >= 4:
                return True
        return False

    def _is_range_preference(self, value: str) -> bool:
        if not value:
            return False
        normalized = self._standardize_range_expression(value)
        if "-" not in normalized:
            return False
        parts = [part.strip() for part in normalized.split("-") if part.strip()]
        if len(parts) != 2:
            return False
        return all(self._token_to_number(part) is not None for part in parts)

    def _parse_range(self, value: str) -> Optional[Tuple[float, float]]:
        if not value:
            return None
        normalized = self._standardize_range_expression(value)
        parts = [part.strip() for part in normalized.split("-") if part.strip()]
        if len(parts) != 2:
            return None
        start = self._token_to_number(parts[0])
        end = self._token_to_number(parts[1])
        if start is None or end is None:
            return None
        if start > end:
            start, end = end, start
        return start, end

    def _price_in_range(self, price: float, range_value: str) -> bool:
        bounds = self._parse_range(range_value)
        if not bounds:
            return False
        start, end = bounds
        return start <= price <= end

    def _with_debug(
        self,
        response: Dict[str, Any],
        *,
        state: Optional[ConversationState] = None,
        stage: Optional[str] = None,
        snapshot: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        if not self.debug_mode:
            return response

        if snapshot is None:
            snapshot = self._collect_debug_snapshot(state, stage or "unknown")
        elif stage and "stage" not in snapshot:
            snapshot = dict(snapshot)
            snapshot.setdefault("stage", stage)

        if snapshot is None:
            snapshot = {"stage": stage or "unknown"}

        debug_response = dict(response)
        debug_response["debug_info"] = snapshot
        return debug_response

    def _collect_debug_snapshot(
        self, state: Optional[ConversationState], stage: str
    ) -> Optional[Dict[str, Any]]:
        if state is None:
            return {"stage": stage, "state": None}

        snapshot: Dict[str, Any] = {
            "stage": stage,
            "category_id": state.category_id,
            "category_name": state.category_name,
            "turn_count": state.turn_count,
            "max_turns": state.max_turns,
            "preferences": dict(state.collected_preferences),
            "last_question_feature": state.last_question_feature,
            "prioritized_features": [
                {
                    "feature_key": item.get("feature_key"),
                    "template": item.get("question_template"),
                }
                for item in state.prioritized_features[:8]
            ],
            "candidate_count": len(state.current_candidates),
            "candidates_preview": [],
        }

        for candidate in state.current_candidates[:3]:
            if not isinstance(candidate, dict):
                continue
            extras = self._ensure_extra_features_dict(candidate)
            members = self._normalize_members(candidate.get("members"))
            shops_lookup: Dict[str, Any] = {}
            members_data: List[Dict[str, Any]] = []
            if members:
                members_data = self.feature_agent.get_members_data(members)
                shop_ids = [
                    str(item.get("shop_id"))
                    for item in members_data
                    if item.get("shop_id") is not None
                ]
                if shop_ids:
                    shops_lookup = self.feature_agent.get_shops_lookup(shop_ids)
            candidate_entry = {
                "product_id": candidate.get("product_id"),
                "title": candidate.get("persian_name")
                or candidate.get("product_title")
                or candidate.get("english_name")
                or candidate.get("title"),
                "score": candidate.get("_score"),
                "extra_features": extras,
                "members": members_data,
                "shops": shops_lookup,
            }
            cities_lookup: Dict[str, Any] = {}
            if shops_lookup:
                city_ids = [
                    str(shop.get("city_id"))
                    for shop in shops_lookup.values()
                    if shop.get("city_id") is not None
                ]
                if city_ids:
                    cities_lookup = self.feature_agent.get_cities_lookup(city_ids)
            if cities_lookup:
                candidate_entry["cities"] = cities_lookup
            snapshot["candidates_preview"].append(
                candidate_entry
            )

        if self.debug_mode:
            logger.debug("Interactive assistant snapshot: %s", snapshot)

        return snapshot

    def _build_interactive_detection_prompt(self, raw_query: str, cleaned_query: str) -> str:
        return (
            "You are a classifier for a Persian e-commerce assistant.\n"
            "Decide whether the query is too open-ended or lacks identifiers, requiring a multi-turn clarification flow.\n"
            "Mark needs_interactive true when the user asks for help choosing, compares options, or omits specific product codes.\n"
            "Return JSON {\"needs_interactive\": true/false}.\n\n"
            f"Raw Query: {raw_query}\n"
            f"Cleaned Query: {cleaned_query}"
        )

    def _build_category_prompt(self, user_query: str, candidates: List[Dict[str, Any]]) -> str:
        return (
            "You are a category selection expert for a Persian e-commerce assistant.\n"
            "Choose the candidate category that best matches the user query, using titles and scores as hints.\n"
            "Return JSON {\"category_id\": int, \"confidence\": float}. Do not add extra text.\n\n"
            f"User Query: \"{user_query}\"\n"
            f"Candidates: {json.dumps(candidates, ensure_ascii=False)}"
        )

    def _build_feature_prompt(
        self, user_query: str, category_name: Optional[str], feature_stats: Dict[str, int]
    ) -> str:
        return (
            "You are a product specification strategist for an interactive shopping assistant.\n"
            "Given the user query and the distribution of available features, pick up to five discriminating features to clarify with the user.\n"
            "Favor attributes that narrow the catalog quickly (capacity, size, price_range, brand, color, special functions).\n"
            "If the user already states a constraint (e.g. قیمت یا ظرفیت), reflect it inside user_constraints so it is captured immediately.\n"
            "Return JSON with keys prioritized_features (list of {feature_key, question_template}) and user_constraints (object).\n"
            "Templates should be short Persian questions ready to ask.\n\n"
            f"User Query: \"{user_query}\"\n"
            f"Category: \"{category_name or ''}\"\n"
            f"Feature Frequency: {json.dumps(feature_stats, ensure_ascii=False)}"
        )

    def _build_question_prompt(
        self,
        feature_key: str,
        category_name: Optional[str],
        options: List[str],
        collected: Dict[str, str],
    ) -> str:
        return (
            "You are crafting the next clarifying message for a Persian shopping assistant.\n"
            "Ask about the target feature in a friendly, conversational tone.\n"
            "Mention 2-4 common options only when helpful, and avoid repeating preferences the user already confirmed.\n"
            "Return only the question text in Persian, no explanations.\n"
            f"Feature key: {feature_key}\n"
            f"Category: {category_name or ''}\n"
            f"Suggested options: {json.dumps(options, ensure_ascii=False)}\n"
            f"Collected preferences so far: {json.dumps(collected, ensure_ascii=False)}"
        )

    def _build_preference_prompt(
        self,
        *,
        user_response: str,
        category_name: Optional[str],
        features_catalog: List[Dict[str, Any]],
        known_preferences: Dict[str, str],
        last_feature: Optional[str],
    ) -> str:
        return (
            "You are an information extraction assistant for an interactive shopping chatbot.\n"
            "Analyze the Persian user reply and capture every product preference they mentioned.\n"
            "Map each detail to one of the known feature keys, using synonyms when needed.\n"
            "If the user states multiple preferences (e.g. capacity AND color), extract them all.\n"
            "Convert Persian digits to English digits but keep the surrounding text (units, words).\n"
            "Represent price ranges with a single hyphen, e.g. 500000-700000.\n"
            "Only mark needs_clarification as true when the reply is empty or contradictory.\n"
            "Return JSON with this exact shape: {\n"
            "  \"preferences\": {\"feature_key\": \"value\"},\n"
            "  \"needs_clarification\": false,\n"
            "  \"clarifying_question\": null\n"
            "}.\n"
            "Do not invent new feature keys.\n"
            "Leave clarifying_question null unless you truly need one.\n\n"
            f"Category: {category_name or ''}\n"
            f"Known feature hints: {json.dumps(features_catalog, ensure_ascii=False)}\n"
            f"Already collected preferences: {json.dumps(known_preferences, ensure_ascii=False)}\n"
            f"Last asked feature (may be null): {last_feature}\n"
            f"User reply: \"{user_response}\""
        )


_interactive_agent: Optional[InteractiveShoppingAgent] = None


def get_interactive_assistant() -> InteractiveShoppingAgent:
    global _interactive_agent
    if _interactive_agent is None:
        _interactive_agent = InteractiveShoppingAgent()
    return _interactive_agent
