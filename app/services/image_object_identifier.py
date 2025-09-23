import base64
import requests
import json
import logging
from typing import Optional, Tuple, Dict, Any
from langchain.chat_models import ChatOpenAI
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

class ImageObjectIdentifier:
    def __init__(
        self, 
        api_key: str, 
        base_url: str, 
        model: str = "gpt-4.1-mini", 
        temperature: float = 0.1,
        max_retries: int = 3,
        timeout: int = 30
    ):
        """
        Initialize the ImageObjectIdentifier with enhanced configuration.
        
        Args:
            api_key: OpenAI API key
            base_url: Base URL for API
            model: Model name to use
            temperature: Creativity level (0.1 for more consistent results)
            max_retries: Number of retries for failed requests
            timeout: Request timeout in seconds
        """
        self.llm = ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature,
            max_tokens=200,  # Limit tokens for efficiency
            request_timeout=timeout
        )
        
        # Setup session with retry strategy
        self.session = requests.Session()
        retry_strategy = Retry(
            total=max_retries,
            backoff_factor=1,
            status_forcelist=[429, 500, 502, 503, 504],
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("http://", adapter)
        self.session.mount("https://", adapter)
        
        # Cache for base64 images to avoid re-encoding
        self._image_cache = {}
        
        logging.basicConfig(level=logging.INFO)
        self.logger = logging.getLogger(__name__)

    def _validate_image_url(self, image_url: str) -> bool:
        """Validate if the image URL is properly formatted."""
        return image_url.startswith(('http://', 'https://'))

    def get_base64_encoded_image(self, image_url: str) -> str:
        """
        Get base64 encoded image with caching and error handling.
        
        Args:
            image_url: URL of the image
            
        Returns:
            Base64 encoded image string
            
        Raises:
            requests.RequestException: If image cannot be fetched
            ValueError: If image URL is invalid
        """
        if not self._validate_image_url(image_url):
            raise ValueError(f"Invalid image URL: {image_url}")
        
        # Check cache first
        if image_url in self._image_cache:
            self.logger.info(f"Using cached image for {image_url}")
            return self._image_cache[image_url]
        
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            response = self.session.get(image_url, headers=headers, timeout=30)
            response.raise_for_status()
            
            # Validate content type
            content_type = response.headers.get('content-type', '').lower()
            if not any(img_type in content_type for img_type in ['image/', 'jpeg', 'jpg', 'png', 'webp']):
                raise ValueError(f"Invalid content type: {content_type}")
            
            image_data = response.content
            if len(image_data) == 0:
                raise ValueError("Empty image data received")
                
            base64_image = base64.b64encode(image_data).decode("utf-8")
            
            # Cache the result
            self._image_cache[image_url] = base64_image
            
            return base64_image
            
        except requests.RequestException as e:
            self.logger.error(f"Failed to fetch image from {image_url}: {e}")
            raise
        except Exception as e:
            self.logger.error(f"Error processing image {image_url}: {e}")
            raise

    def detect_main_object(self, image_url: str, user_description: str) -> str:
        """
        Detect the main object in the image with improved Persian output.
        
        Args:
            image_url: URL of the image
            user_description: User's description of what they're looking for
            
        Returns:
            Persian name of the detected object
        """
        base64_image = self.get_base64_encoded_image(image_url)

        prompt_text = f"""You are an expert object identification specialist. Your task:

User description: "{user_description}"

Steps to follow:
1. Carefully examine the image
2. Identify the main object or product in the image
3. Detect important features (color, material, style)
4. Write only the product name in Persian/Farsi

Important rules:
- Only short product name (maximum 4 words)
- If color/material is clear, include it in the name
- Priority: Image first, then user description as hint
- Response must be completely in Persian/Farsi
- No explanations, just the product name

Correct examples:
- "فرش دستباف قرمز"
- "کوسن طرح‌دار آبی"  
- "لیوان شیشه‌ای شفاف"

Response:"""

        message = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}"
                        }
                    }
                ]
            }
        ]
        
        try:
            response = self.llm.invoke(message)
            result = response.content.strip()
            
            # Clean up the response
            if result.startswith('"') and result.endswith('"'):
                result = result[1:-1]
                
            return result
        except Exception as e:
            self.logger.error(f"Error in object detection: {e}")
            return "شیء نامشخص"

    def query_maker(self, image_url: str, user_description: str) -> str:
        """
        Generate optimized search query for the detected product.
        
        Args:
            image_url: URL of the image
            user_description: User's description
            
        Returns:
            Optimized search query
        """
        detected_object_info = self.detect_main_object(image_url, user_description)
        base64_image = self.get_base64_encoded_image(image_url)

        prompt = f"""You are a search query optimization expert.

Detected product: "{detected_object_info}"
User request: "{user_description}"

Your task:
1. Extract ONLY features that are clearly visible in the image:
   - Color (only if clearly visible)
   - Pattern/design (only visible patterns like floral, geometric, striped)
   - Shape and form (round, square, rectangular, etc.)
   - Brand/text (only if readable text/logos are visible)
   - Style (modern, classic, traditional - only if visually obvious)

2. IMPORTANT - DO NOT include features that are NOT visually determinable:
   - Material texture you cannot see (like "velvet", "cotton", "silk" unless clearly visible texture)
   - Temperature properties (warm, cool, soft, hard)
   - Quality or grade (high-quality, premium, cheap)
   - Specific material names unless clearly labeled or user mentioned them
   - Size descriptions unless clearly comparable to other objects

3. Use information from user description for non-visible features:
   - If user mentions material (like "مخمل", "پنبه", "ابریشم") - include it
   - If user mentions specific properties - include them
   - Combine user-provided info with visible features

4. Create optimized search query in Persian/Farsi:
   - Start with main product name
   - Add visible colors/patterns
   - Add user-mentioned materials/properties
   - Keep it natural and searchable

Examples:
- Image shows blue blanket, user says nothing about material → "پتو آبی"
- Image shows blue blanket, user mentions "پتو مخمل" → "پتو مخمل آبی" 
- Image shows patterned rug, user says "فرش ایرانی" → "فرش ایرانی طرح‌دار"

5. Response format:
   - Return ONLY the search query as a plain string
   - No quotes, no explanations, no additional text
   - Just the Persian search terms

Search query:"""

        message = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}"
                        }
                    }
                ]
            }
        ]
        
        try:
            response = self.llm.invoke(message)
            result = response.content.strip()
            
            # Clean up the response
            result = result.replace('"', '').replace('کوئری جستجو:', '').strip()
            
            return result
        except Exception as e:
            self.logger.error(f"Error in query generation: {e}")
            return detected_object_info

    def _classify_user_intent(self, user_query: str) -> Dict[str, Any]:
        """
        Classify user intent with improved accuracy.
        
        Args:
            user_query: User's query
            
        Returns:
            Dictionary containing intent classification
        """
        intent_prompt = f"""You are a user intent understanding expert. Analyze the user's message:

User message: "{user_query}"

Intent types:
1. Object identification: User wants to know what this is
   - Keywords: "what is", "what's this", "identify", "tell me what", "چیه", "چی هست", "این چیست"
   
2. Product search: User wants to find/search for the product
   - Keywords: "find", "search", "where to buy", "looking for", "پیدا کن", "جستجو", "کجا بخرم", "دنبال این"

Respond only with JSON:
{{"productRequest": true}} for product search
{{"productRequest": false}} for object identification

JSON:"""

        intent_message = [
            {
                "role": "user",
                "content": [{"type": "text", "text": intent_prompt}]
            }
        ]

        try:
            intent_response = self.llm.invoke(intent_message)
            result_json = json.loads(intent_response.content.strip())
            return result_json
        except (json.JSONDecodeError, Exception) as e:
            self.logger.warning(f"Intent classification failed: {e}")
            # Fallback: simple keyword detection
            search_keywords = ['پیدا', 'جستجو', 'کجا', 'بخرم', 'دنبال', 'همین', 'میخوام', 'search', 'find']
            wants_product = any(keyword in user_query.lower() for keyword in search_keywords)
            return {"productRequest": wants_product}

    def process_user_query(self, image_url: str, user_query: str) -> Tuple[str, str]:
        """
        Process user query and return appropriate response with intent info.
        
        Args:
            image_url: URL of the image
            user_query: User's query
            
        Returns:
            Tuple of (result, intent_type)
        """
        try:
            intent_result = self._classify_user_intent(user_query)
            wants_product = intent_result.get("productRequest", False)
            
            if wants_product:
                result = self.query_maker(image_url, user_query)
                return result, "search_query"
            else:
                result = self.detect_main_object(image_url, user_query)
                return result, "object_identification"
                
        except Exception as e:
            self.logger.error(f"Error processing user query: {e}")
            # Fallback to object detection
            try:
                result = self.detect_main_object(image_url, user_query)
                return result, "object_identification"
            except Exception as fallback_error:
                self.logger.error(f"Fallback also failed: {fallback_error}")
                return "خطا در پردازش تصویر", "error"

    def clear_cache(self):
        """Clear the image cache to free memory."""
        self._image_cache.clear()
        self.logger.info("Image cache cleared")

# Example usage
# if __name__ == "__main__":
#     # Initialize with your credentials
#     identifier = ImageObjectIdentifier(
#         api_key="trb-5e5dbed606284c68df-d9cc-401b-8fb5-dabe83edbcf8",
#         base_url="https://turbo.torob.com/v1",
#         temperature=0.1
#     )
    
#     # Example usage
#     image_url = "https://image.torob.com/base/images/7i/p6/7ip6Yt4qrJWb_ra8.jpg"
#     user_query = "این محصولو واسم پیدا میکنی؟"
    
#     result, intent = identifier.process_user_query(image_url, user_query)
#     print(f"Result: {result}")
#     print(f"Intent: {intent}")