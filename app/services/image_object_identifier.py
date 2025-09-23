import base64
import json
import logging
from typing import Any, Dict, List, Optional, Tuple

import httpx
from openai import OpenAI, OpenAIError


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

        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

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
            return encoded.strip()

        if not self._validate_image_url(image_source):
            raise ValueError(f"Invalid image URL: {image_source}")

        if image_source in self._image_cache:
            self.logger.info("Using cached image for %s", image_source)
            return self._image_cache[image_source]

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
            self._image_cache[image_source] = base64_image
            return base64_image

        except httpx.HTTPError as exc:
            self.logger.error("Failed to fetch image from %s: %s", image_source, exc)
            raise
        except Exception as exc:  # pragma: no cover - defensive
            self.logger.error("Error processing image %s: %s", image_source, exc)
            raise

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

    def query_maker(self, image_source: str, user_description: str) -> str:
        """Generate an optimized search query from the detected product."""
        detected_object_info = self.detect_main_object(image_source, user_description)
        base64_image = self.get_base64_encoded_image(image_source)

        prompt = f"""You are a search query optimization expert.\n\nDetected product: \"{detected_object_info}\"\nUser request: \"{user_description}\"\n\nYour task:\n1. Extract ONLY features that are clearly visible in the image:\n   - Color (only if clearly visible)\n   - Pattern/design (only visible patterns like floral, geometric, striped)\n   - Shape and form (round, square, rectangular, etc.)\n   - Brand/text (only if readable text/logos are visible)\n   - Style (modern, classic, traditional - only if visually obvious)\n\n2. IMPORTANT - DO NOT include features that are NOT visually determinable:\n   - Material texture you cannot see (like \"velvet\", \"cotton\", \"silk\" unless clearly visible texture)\n   - Temperature properties (warm, cool, soft, hard)\n   - Quality or grade (high-quality, premium, cheap)\n   - Specific material names unless clearly labeled or user mentioned them\n   - Size descriptions unless clearly comparable to other objects\n\n3. Use information from user description for non-visible features:\n   - If user mentions material (like \"مخمل\", \"پنبه\", \"ابریشم\") - include it\n   - If user mentions specific properties - include them\n   - Combine user-provided info with visible features\n\n4. Create optimized search query in Persian/Farsi:\n   - Start with main product name\n   - Add visible colors/patterns\n   - Add user-mentioned materials/properties\n   - Keep it natural and searchable\n\nExamples:\n- Image shows blue blanket, user says nothing about material → \"پتو آبی\"\n- Image shows blue blanket, user mentions \"پتو مخمل\" → \"پتو مخمل آبی\"\n- Image shows patterned rug, user says \"فرش ایرانی\" → \"فرش ایرانی طرح‌دار\"\n\n5. Response format:\n   - Return ONLY the search query as a plain string\n   - No quotes, no explanations, no additional text\n   - Just the Persian search terms\n\nSearch query:"""

        message = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"},
                    },
                ],
            }
        ]

        try:
            result = self._run_chat_completion(message)
            result = result.replace('"', "").replace("کوئری جستجو:", "").strip()
            return result
        except Exception as exc:  # pragma: no cover - defensive
            self.logger.error("Error in query generation: %s", exc)
            return detected_object_info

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

            if wants_product:
                result = self.query_maker(image_source, user_query)
                return result, "search_query"

            result = self.detect_main_object(image_source, user_query)
            return result, "object_identification"

        except Exception as exc:  # pragma: no cover - defensive
            self.logger.error("Error processing user query: %s", exc)
            try:
                fallback_result = self.detect_main_object(image_source, user_query)
                return fallback_result, "object_identification"
            except Exception as fallback_exc:  # pragma: no cover - defensive
                self.logger.error("Fallback also failed: %s", fallback_exc)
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

    image_url = "https://image.torob.com/base/images/7i/p6/7ip6Yt4qrJWb_ra8.jpg"
    user_query = "این محصولو واسم پیدا میکنی؟"

    result, intent = identifier.process_user_query(image_url, user_query)
    print(f"Result: {result}")
    print(f"Intent: {intent}")
