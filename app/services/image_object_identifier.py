import base64
import binascii
import hashlib
import imghdr
import json
import logging
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import httpx
from openai import OpenAI, OpenAIError
import asyncio

try:
    from app.services.image_Product_Finder import (
        UnifiedImageSearchPipeline,
        search_sync,
    )
except ImportError:  # pragma: no cover - optional dependency
    UnifiedImageSearchPipeline = None
    search_sync = None

_INLINE_BASE64_PATTERN = re.compile(r"^[A-Za-z0-9+/=\s]+$")

class ImageObjectIdentifier:
    def __init__(
        self,
        api_key: str,
        base_url: Optional[str] = None,
        model: str = "gpt-4.1-mini",
        temperature: float = 0.1,
        max_retries: int = 3,
        timeout: int = 30,
    ):
        """Initialize the ImageObjectIdentifier with OpenAI and HTTP clients."""
        client_kwargs: Dict[str, Any] = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url

        self._client = OpenAI(**client_kwargs)
        self._model = model
        self._temperature = temperature
        self._max_tokens = 200

        self._max_retries = max_retries
        self._http_client = httpx.Client(timeout=timeout)

        self._image_cache: Dict[str, str] = {}

        # Get GitHub Models credentials from environment or use provided values
        pipeline_api_key = os.getenv("GITHUB_TOKEN", api_key)
        pipeline_base_url = os.getenv(
            "GITHUB_MODELS_BASE_URL", base_url or "https://models.github.ai/inference"
        )

        if UnifiedImageSearchPipeline is None:
            self.unified_search_pipeline = None
        else:
            self.unified_search_pipeline = UnifiedImageSearchPipeline(
                es_index=os.getenv(
                    "ELASTICSEARCH_IMAGE_HASH_INDEX", "based_products_image_hash"
                ),
                api_key=pipeline_api_key,
                base_url=pipeline_base_url,
                temperature=0.1,
                n_candidates=100,
                top_k_layer2=10,
            )

        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

    @staticmethod
    def _summarise_image_bytes(image_bytes: bytes) -> Dict[str, Any]:
        digest = hashlib.sha256(image_bytes).hexdigest()[:12]
        image_format = imghdr.what(None, image_bytes) or "unknown"
        return {
            "sha256": digest,
            "decoded_len": len(image_bytes),
            "format": image_format,
        }

    @staticmethod
    def _normalise_base64_payload(payload: str) -> str:
        return re.sub(r"\s+", "", payload)

    def _extract_inline_base64(self, image_source: str) -> Optional[Tuple[str, Dict[str, Any]]]:
        stripped = image_source.strip()
        if not stripped:
            return None

        if not _INLINE_BASE64_PATTERN.fullmatch(stripped):
            return None

        normalised = self._normalise_base64_payload(stripped)
        if len(normalised) < 64:
            return None

        try:
            decoded = base64.b64decode(normalised, validate=True)
        except (binascii.Error, ValueError):
            return None

        if len(decoded) < 64:
            return None

        metadata = self._summarise_image_bytes(decoded)
        canonical_payload = base64.b64encode(decoded).decode("utf-8")
        return canonical_payload, metadata

    def _summarise_base64_payload(self, payload: str) -> Dict[str, Any]:
        try:
            decoded = base64.b64decode(payload, validate=True)
        except (binascii.Error, ValueError):
            return {"sha256": None, "decoded_len": None, "format": "invalid"}

        return self._summarise_image_bytes(decoded)

    @staticmethod
    def _validate_image_url(image_url: str) -> bool:
        """Validate if the image URL is properly formatted."""
        return image_url.startswith(("http://", "https://"))

    def get_base64_encoded_image(self, image_source: str) -> str:
        """Get base64 encoded image from either a data URL or remote resource."""
        data_url_prefix = "data:image"
        if image_source.startswith(data_url_prefix):
            try:
                _, encoded = image_source.split(",", 1)
            except ValueError as exc:
                raise ValueError("Invalid data URL format for image") from exc
            encoded_image = encoded.strip()
            metadata = self._summarise_base64_payload(encoded_image)
            self.logger.info(
                "Received data URL image | format=%s | decoded_len=%sB | sha256=%s",
                metadata.get("format"),
                metadata.get("decoded_len"),
                metadata.get("sha256"),
            )
            return encoded_image

        inline_result = self._extract_inline_base64(image_source)
        if inline_result is not None:
            encoded_image, metadata = inline_result
            self.logger.info(
                "Received inline base64 image | format=%s | decoded_len=%sB | sha256=%s",
                metadata.get("format"),
                metadata.get("decoded_len"),
                metadata.get("sha256"),
            )
            return encoded_image

        if not self._validate_image_url(image_source):
            raise ValueError(f"Invalid image URL: {image_source}")

        if image_source in self._image_cache:
            cached_payload = self._image_cache[image_source]
            metadata = self._summarise_base64_payload(cached_payload)
            self.logger.info(
                "Using cached image for %s | format=%s | decoded_len=%sB | sha256=%s",
                image_source,
                metadata.get("format"),
                metadata.get("decoded_len"),
                metadata.get("sha256"),
            )
            return cached_payload

        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        }

        try:
            for attempt in range(1, self._max_retries + 1):
                try:
                    response = self._http_client.get(image_source, headers=headers)
                    response.raise_for_status()
                    break
                except httpx.HTTPError as exc:
                    self.logger.warning(
                        "Image fetch failed (attempt %s/%s): %s",
                        attempt,
                        self._max_retries,
                        exc,
                    )
                    if attempt == self._max_retries:
                        raise

            content_type = response.headers.get("content-type", "").lower()
            if not any(
                img_type in content_type
                for img_type in ["image/", "jpeg", "jpg", "png", "webp"]
            ):
                raise ValueError(f"Invalid content type: {content_type}")

            image_data = response.content
            if not image_data:
                raise ValueError("Empty image data received")

            base64_image = base64.b64encode(image_data).decode("utf-8")
            metadata = self._summarise_image_bytes(image_data)
            self.logger.info(
                "Downloaded image | url=%s | format=%s | decoded_len=%sB | sha256=%s",
                image_source,
                metadata.get("format"),
                metadata.get("decoded_len"),
                metadata.get("sha256"),
            )
            self._image_cache[image_source] = base64_image
            return base64_image

        except httpx.HTTPError as exc:
            self.logger.error("Failed to fetch image from %s: %s", image_source, exc)
            raise
        except Exception as exc:  # pragma: no cover - defensive
            self.logger.error("Error processing image %s: %s", image_source, exc)
            raise

    async def _get_random_key_from_image(self, base64_image: str) -> str:
        """Helper async method to get random_key using UnifiedImageSearchPipeline"""
        if self.unified_search_pipeline is None:
            raise RuntimeError("Unified image search pipeline is not available")
        return await self.unified_search_pipeline.search(base64_image)

    def query_maker(self, image_source: str, user_description: str) -> str:
        """Generate an optimized search query from the detected product using UnifiedImageSearchPipeline for random_key."""
        detected_object_info = self.detect_main_object(image_source, user_description)
        base64_image = self.get_base64_encoded_image(image_source)

        # Run async search to get random_key
        try:
            if self.unified_search_pipeline is None:
                raise RuntimeError("Unified image search pipeline is not available")
            random_key = asyncio.run(self._get_random_key_from_image(base64_image))
        except Exception as exc:
            self.logger.error("Error in getting random_key from image: %s", exc)
            random_key = detected_object_info

        return random_key

    def _run_chat_completion(
        self,
        messages: List[Dict[str, Any]],
        *,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> str:
        try:
            completion = self._client.chat.completions.create(
                model=self._model,
                messages=messages,
                temperature=temperature if temperature is not None else self._temperature,
                max_tokens=max_tokens if max_tokens is not None else self._max_tokens,
            )
        except OpenAIError as exc:
            self.logger.error("OpenAI chat completion failed: %s", exc)
            raise

        choices = getattr(completion, "choices", [])
        if not choices:
            raise RuntimeError("OpenAI returned no choices for chat completion")

        message = choices[0].message
        content = getattr(message, "content", "")

        if isinstance(content, str):
            return content.strip()

        if isinstance(content, list):
            combined = "".join(
                part.get("text", "") for part in content if isinstance(part, dict)
            )
            return combined.strip()

        return str(content).strip()

    def detect_main_object(self, image_source: str, user_description: str) -> str:
        """Detect the main object in an image and return its Persian name."""
        base64_image = self.get_base64_encoded_image(image_source)

        prompt_text = f"""You are an expert object identification specialist. Your task:\n\nUser description: \"{user_description}\"\n\nSteps to follow:\n1. Carefully examine the image\n2. Identify the main object or product in the image\n3. Detect important features (color, material, style)\n4. Write only the product name in Persian/Farsi\n\nImportant rules:\n- Only short product name (maximum 4 words)\n- If color/material is clear, include it in the name\n- Priority: Image first, then user description as hint\n- Response must be completely in Persian/Farsi\n- No explanations, just the product name\n\nCorrect examples:\n- \"فرش دستباف قرمز\"\n- \"کوسن طرح‌دار آبی\"\n- \"لیوان شیشه‌ای شفاف\"\n\nResponse:"""

        message = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                    },
                ],
            }
        ]

        try:
            result = self._run_chat_completion(message)
            if result.startswith('"') and result.endswith('"'):
                result = result[1:-1]
            return result
        except Exception as exc:  # pragma: no cover - defensive
            self.logger.error("Error in object detection: %s", exc)
            return "شیء نامشخص"

    def _classify_user_intent(self, user_query: str) -> Dict[str, Any]:
        """Classify whether the user wants object identification or product search."""
        intent_prompt = f"""You are a user intent understanding expert. Analyze the user's message:\n\nUser message: \"{user_query}\"\n\nIntent types:\n1. Object identification: User wants to know what this is\n   - Keywords: \"what is\", \"what's this\", \"identify\", \"tell me what\", \"چیه\", \"چی هست\", \"این چیست\"\n   \n2. Product search: User wants to find/search for the product\n   - Keywords: \"find\", \"search\", \"where to buy\", \"looking for\", \"پیدا کن\", \"جستجو\", \"کجا بخرم\", \"دنبال این\"\n\nRespond only with JSON:\n{{\"productRequest\": true}} for product search\n{{\"productRequest\": false}} for object identification\n\nJSON:"""

        messages = [{"role": "user", "content": intent_prompt}]

        try:
            response_text = self._run_chat_completion(
                messages, max_tokens=20, temperature=0
            )
            return json.loads(response_text)
        except (json.JSONDecodeError, Exception) as exc:
            self.logger.warning("Intent classification failed: %s", exc)
            search_keywords = [
                "پیدا",
                "جستجو",
                "کجا",
                "بخرم",
                "دنبال",
                "همین",
                "میخوام",
                "search",
                "find",
            ]
            wants_product = any(
                keyword in user_query.lower() for keyword in search_keywords
            )
            return {"productRequest": wants_product}

    def process_user_query(self, image_source: str, user_query: str) -> Tuple[str, str]:
        """Process the user query and return either a description or search query."""
        try:
            intent_result = self._classify_user_intent(user_query)
            wants_product = intent_result.get("productRequest", False)
            self.logger.info(
                "Intent classification | product_request=%s | query_chars=%s",
                wants_product,
                len(user_query),
            )

            if wants_product:
                base64_image = self.get_base64_encoded_image(image_source)
                metadata = self._summarise_base64_payload(base64_image)
                self.logger.info(
                    "Running unified search pipeline | format=%s | decoded_len=%sB | sha256=%s",
                    metadata.get("format"),
                    metadata.get("decoded_len"),
                    metadata.get("sha256"),
                )
                if self.unified_search_pipeline is None or search_sync is None:
                    self.logger.warning(
                        "Unified search pipeline unavailable; falling back to object identification result"
                    )
                    fallback = self.detect_main_object(image_source, user_query)
                    return fallback, "object_identification"

                result = search_sync(self.unified_search_pipeline, base64_image)
                self.logger.info(
                    "Unified search pipeline result | random_key=%s", result
                )
                return result, "search_query"

            result = self.detect_main_object(image_source, user_query)
            self.logger.info("Object identification result | name=%s", result)
            return result, "object_identification"

        except Exception as exc:  # pragma: no cover - defensive
            self.logger.exception("Error processing user query")
            try:
                fallback_result = self.detect_main_object(image_source, user_query)
                self.logger.info(
                    "Fallback object identification result | name=%s",
                    fallback_result,
                )
                return fallback_result, "object_identification"
            except Exception as fallback_exc:  # pragma: no cover - defensive
                self.logger.exception("Fallback also failed")
                return "خطا در پردازش تصویر", "error"

    def clear_cache(self) -> None:
        """Clear the image cache to free memory."""
        self._image_cache.clear()
        self.logger.info("Image cache cleared")


if __name__ == "__main__":
    identifier = ImageObjectIdentifier(
        api_key="trb-5e5dbed606284c68df-d9cc-401b-8fb5-dabe83edbcf8",
        base_url="https://turbo.torob.com/v1",
        temperature=0.1,
    )

    image_url = "http://127.0.0.1:8888/files/output/1404-07-01_225411_t1390-9e_f25d3bd6_%D9%84%D8%B7%D9%81%D8%A7_%DB%8C%DA%A9_%D9%85%D8%AD%D8%B5%D9%88%D9%84_%D9%85%D8%B1%D8%AA%D8%A8%D8%B7_%D9%85%D9%86%D8%A7%D8%B3%D8%A8_%D8%A8%D8%A7_%D8%AA%D8%B5%D9%88%DB%8C%D8%B1_%D8%A8%D9%87_%D9%85.jpg"
    user_query = "این محصولو چیه؟"

    result, intent = identifier.process_user_query(image_url, user_query)
    print(f"Result: {result}")
    print(f"Intent: {intent}")
