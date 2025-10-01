import logging
import os
import numpy as np
from typing import List, Dict, Union, Optional
import imagehash
from PIL import Image
import time
import cv2
import aiohttp
import asyncio
import base64
import requests
from io import BytesIO

from elasticsearch import Elasticsearch
from langchain.chat_models import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage


class UnifiedImageSearchPipeline:
    def __init__(
        self,
        es_index: str = "based_products_image_hash",
        api_key: str = None,
        base_url: Optional[str] = None,
        model: str = "gpt-4o-mini",
        temperature: float = 0.1,
        n_candidates: int = 100,
        top_k_layer2: int = 10,
        layer2_nfeatures: int = 500,
        layer2_match_threshold: int = 60,
        max_concurrency: int = 20,
    ):
        """
        Unified pipeline for 3-layer image search using Elasticsearch

        Args:
            es_index: Elasticsearch index name containing image hashes
            api_key: OpenAI API key for Layer 3
            base_url: Optional base URL for OpenAI API
            model: Vision-capable LLM model name
            temperature: Sampling temperature for generation
            n_candidates: Number of candidates from Layer 1
            top_k_layer2: Number of candidates to pass to Layer 3
            layer2_nfeatures: Number of ORB features for Layer 2
            layer2_match_threshold: Distance threshold for ORB matching
            max_concurrency: Max concurrent connections for image downloads
        """
        self.logger = logging.getLogger(f"{__name__}.UnifiedImageSearchPipeline")

        # Elasticsearch setup
        self.es_index = es_index
        self.es_client = self._init_elasticsearch()

        # Layer 1 setup
        self.n_candidates = n_candidates
        self.dataset_keys = []
        self.dataset_hashes = None
        self.dataset_urls = []
        self._load_dataset_from_es()

        # Layer 2 setup
        self.orb = cv2.ORB_create(nfeatures=layer2_nfeatures)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self.match_threshold = layer2_match_threshold
        self.semaphore = asyncio.Semaphore(max_concurrency)
        self.top_k_layer2 = top_k_layer2

        # Layer 3 setup
        self.llm = ChatOpenAI(
            api_key=api_key, base_url=base_url, model=model, temperature=temperature
        )

        self.logger.info(
            "Unified image search pipeline initialised | dataset_size=%s | layer1_candidates=%s | layer2_top_k=%s",
            len(self.dataset_keys),
            self.n_candidates,
            self.top_k_layer2,
        )

    def _init_elasticsearch(self) -> Elasticsearch:
        """Initialize Elasticsearch client from environment variables"""
        es_url = os.getenv("ELASTICSEARCH_URL")
        es_user = os.getenv("ELASTICSEARCH_USERNAME")
        es_password = os.getenv("ELASTICSEARCH_PASSWORD")

        if not es_url:
            raise ValueError("ELASTICSEARCH_URL not set in environment")

        if es_user and es_password:
            client = Elasticsearch(
                hosts=[es_url],
                basic_auth=(es_user, es_password),
                verify_certs=True,
                request_timeout=30,
                retry_on_timeout=True,
                max_retries=3,
            )
            self.logger.info("Elasticsearch client initialized with authentication")
        else:
            client = Elasticsearch(
                hosts=[es_url],
                verify_certs=True,
                request_timeout=30,
            )
            self.logger.info("Elasticsearch client initialized without authentication")

        return client

    def _load_dataset_from_es(self):
        """Load dataset from Elasticsearch and prepare for searching"""
        try:
            # Scroll through all documents in the index
            self.logger.info(
                "Loading dataset from Elasticsearch index: %s", self.es_index
            )

            query = {
                "query": {"match_all": {}},
                "_source": ["random_key", "image_phash", "image_url"],
                "size": 10000,  # Fetch in batches
            }

            # Initialize lists
            keys = []
            hashes = []
            urls = []

            # Use scroll API for large datasets
            scroll = self.es_client.search(index=self.es_index, body=query, scroll="5m")

            scroll_id = scroll["_scroll_id"]
            hits = scroll["hits"]["hits"]

            while hits:
                for hit in hits:
                    source = hit["_source"]
                    if "image_phash" in source and source["image_phash"]:
                        keys.append(source.get("random_key"))
                        hashes.append(source.get("image_phash"))
                        urls.append(source.get("image_url"))

                # Get next batch
                scroll = self.es_client.scroll(scroll_id=scroll_id, scroll="5m")
                scroll_id = scroll["_scroll_id"]
                hits = scroll["hits"]["hits"]

            # Clear scroll
            self.es_client.clear_scroll(scroll_id=scroll_id)

            # Store data
            self.dataset_keys = keys
            self.dataset_urls = urls

            # Convert hashes to bit arrays
            self.dataset_hashes = np.array([self._phash_to_bits(h) for h in hashes])

            self.logger.info(
                "Dataset loaded from Elasticsearch | index=%s | entries=%s",
                self.es_index,
                len(self.dataset_keys),
            )

        except Exception as e:
            self.logger.error("Failed to load dataset from Elasticsearch: %s", e)
            raise

    def _base64_to_image(self, base64_str: str) -> Image.Image:
        """Convert base64 string to PIL Image"""
        img_bytes = base64.b64decode(base64_str)
        return Image.open(BytesIO(img_bytes)).convert("RGB")

    def _image_to_phash(self, image: Image.Image) -> str:
        """Convert PIL Image to pHash hex string"""
        phash = imagehash.phash(image)
        return str(phash)

    @staticmethod
    def _phash_to_bits(hash_str: str) -> np.ndarray:
        """Convert hex pHash string to 64-bit numpy array"""
        hash_int = int(hash_str, 16)
        bits = np.array(
            [(hash_int >> i) & 1 for i in range(63, -1, -1)], dtype=np.uint8
        )
        return bits

    @staticmethod
    def _hamming_distance(
        query_bits: np.ndarray, dataset_bits: np.ndarray
    ) -> np.ndarray:
        """Vectorized Hamming distance between query and dataset hashes"""
        return np.sum(np.bitwise_xor(query_bits, dataset_bits), axis=1)

    def _layer1_search(self, query_hash: str) -> List[Dict]:
        """Layer 1: pHash-based similarity search"""
        query_bits = self._phash_to_bits(query_hash)
        distances = self._hamming_distance(query_bits, self.dataset_hashes)
        top_indices = np.argsort(distances)[: self.n_candidates]

        candidates = []
        for rank, idx in enumerate(top_indices, 1):
            candidates.append(
                {
                    "rank": rank,
                    "random_key": self.dataset_keys[idx],
                    "image_hash": "".join(f"{b:01b}" for b in self.dataset_hashes[idx]),
                    "hamming_distance": int(distances[idx]),
                    "image_url": self.dataset_urls[idx],
                }
            )

        return candidates

    def _decode_base64_image_cv2(self, base64_str: str):
        """Decode base64 string to OpenCV BGR image"""
        img_bytes = base64.b64decode(base64_str)
        img = Image.open(BytesIO(img_bytes)).convert("RGB")
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    def _encode_cv2_image_to_base64(self, image) -> Optional[str]:
        """Encode an OpenCV BGR image to base64 JPEG."""
        try:
            success, buffer = cv2.imencode(".jpg", image)
            if not success:
                return None
            return base64.b64encode(buffer).decode("utf-8")
        except Exception as exc:  # pragma: no cover - defensive
            self.logger.warning("Failed to encode candidate image to base64: %s", exc)
            return None

    async def _download_image(self, session, url):
        """Async download image and convert to OpenCV BGR"""
        try:
            async with self.semaphore:
                async with session.get(url, timeout=10) as resp:
                    if resp.status != 200:
                        return None
                    content = await resp.read()
            img = Image.open(BytesIO(content)).convert("RGB")
            return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
        except Exception:
            return None

    def _extract_features(self, image):
        """Extract ORB keypoints and descriptors"""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        kp, des = self.orb.detectAndCompute(gray, None)
        return kp, des

    def _match_features(self, des1, des2):
        """Match ORB descriptors using BFMatcher"""
        if des1 is None or des2 is None:
            return 0
        matches = self.matcher.match(des1, des2)
        matches = sorted(matches, key=lambda x: x.distance)
        good_matches = [m for m in matches if m.distance < self.match_threshold]
        return len(good_matches)

    async def _process_candidate(self, session, cand, user_des):
        """Download candidate, extract features and score similarity"""
        if cand["image_url"] is None:
            return None

        cand_img = await self._download_image(session, cand["image_url"])
        if cand_img is None:
            return None

        _, cand_des = self._extract_features(cand_img)
        score = self._match_features(user_des, cand_des)

        encoded_image = self._encode_cv2_image_to_base64(cand_img)
        if encoded_image is None:
            self.logger.warning(
                "Skipping candidate due to missing base64 encoding | random_key=%s | url=%s",
                cand["random_key"],
                cand["image_url"],
            )
            return None

        return {
            "random_key": cand["random_key"],
            "image_url": cand["image_url"],
            "score": score,
            "base64": encoded_image,
        }

    async def _layer2_refine(
        self, user_image_b64: str, candidates: List[Dict]
    ) -> List[Dict]:
        """Layer 2: ORB feature matching refinement"""
        # Extract user image features
        user_img = self._decode_base64_image_cv2(user_image_b64)
        _, user_des = self._extract_features(user_img)

        results = []
        async with aiohttp.ClientSession() as session:
            tasks = [
                self._process_candidate(session, cand, user_des) for cand in candidates
            ]
            for future in asyncio.as_completed(tasks):
                res = await future
                if res:
                    results.append(res)

        # Sort by score and return top_k
        results = sorted(results, key=lambda x: x["score"], reverse=True)
        return results[: self.top_k_layer2]

    def _format_image(self, image: Dict[str, Union[str, bytes]]) -> Dict:
        """Convert image dict into LangChain vision input"""
        if "url" in image and image["url"]:
            return {"type": "image_url", "image_url": {"url": image["url"]}}
        elif "base64" in image and image["base64"]:
            return {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{image['base64']}"},
            }
        else:
            raise ValueError("Image must contain 'url' or 'base64'")

    def _layer3_refine(
        self, query_image: Dict[str, Union[str, bytes]], candidates: List[Dict]
    ) -> str:
        """Layer 3: LLM-based visual comparison"""
        query_input = self._format_image(query_image)

        candidate_inputs = []
        for idx, cand in enumerate(candidates, 1):
            candidate_inputs.append(
                {
                    "type": "text",
                    "text": f"Candidate {idx} - random_key: {cand['random_key']}",
                }
            )
            candidate_inputs.append(
                self._format_image(
                    {"url": cand.get("image_url"), "base64": cand.get("base64")}
                )
            )

        # System prompt for exact match identification
        system_msg = SystemMessage(
            content=(
                "You are an assistant that compares images. "
                "Your task: find which candidate image is most visually similar to the query image. "
                "Important: Respond with ONLY the random_key of the best candidate. "
                "Do not include explanations, text, or formatting."
            )
        )

        user_msg = HumanMessage(
            content=[
                {"type": "text", "text": "Here is the query image:"},
                query_input,
                {
                    "type": "text",
                    "text": "Here are the candidate images. Choose the most visually similar.",
                },
            ]
            + candidate_inputs
        )

        response = self.llm.invoke([system_msg, user_msg])
        return response.content.strip()

    async def search(self, user_image_b64: str) -> str:
        """
        Main search method - returns random_key of best match

        Args:
            user_image_b64: Base64 encoded user query image

        Returns:
            random_key of the best matching product
        """
        # Convert base64 to image and then to pHash
        user_image = self._base64_to_image(user_image_b64)
        query_hash = self._image_to_phash(user_image)

        # Layer 1: pHash similarity search
        layer1_candidates = self._layer1_search(query_hash)
        self.logger.info(
            "Layer 1 completed | query_hash=%s | candidates=%s",
            query_hash,
            len(layer1_candidates),
        )

        # Layer 2: ORB feature matching
        layer2_candidates = await self._layer2_refine(user_image_b64, layer1_candidates)
        self.logger.info(
            "Layer 2 completed | retained_candidates=%s",
            len(layer2_candidates),
        )

        if not layer2_candidates:
            self.logger.warning(
                "Layer 2 produced no candidates; returning top Layer 1 match"
            )
            return layer1_candidates[0]["random_key"] if layer1_candidates else ""

        # Layer 3: LLM visual comparison
        best_match = self._layer3_refine({"base64": user_image_b64}, layer2_candidates)
        self.logger.info("Layer 3 completed | best_match=%s", best_match)

        return best_match


# Synchronous wrapper for use in non-async contexts
def search_sync(pipeline, user_image_b64: str) -> str:
    """
    Synchronous wrapper that handles event loop properly
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        # No running loop, can use asyncio.run()
        return asyncio.run(pipeline.search(user_image_b64))
    else:
        # Already in an event loop, need to use different approach
        import concurrent.futures
        import threading

        def run_in_thread():
            new_loop = asyncio.new_event_loop()
            asyncio.set_event_loop(new_loop)
            try:
                return new_loop.run_until_complete(pipeline.search(user_image_b64))
            finally:
                new_loop.close()

        with concurrent.futures.ThreadPoolExecutor() as executor:
            future = executor.submit(run_in_thread)
            return future.result()


# Usage example - Async context
async def example_usage_async():
    pipeline = UnifiedImageSearchPipeline(
        es_index="based_products_image_hash",
        api_key="your-api-key-here",
        base_url="https://turbo.torob.com/v1",
        temperature=0.1,
        n_candidates=100,
        top_k_layer2=10,
    )

    user_image_b64 = "your-base64-image-string-here"

    # Use await when already in async context
    best_match_key = await pipeline.search(user_image_b64)
    print(f"Best matching product: {best_match_key}")


# Usage example - Sync context (like FastAPI, Django, etc.)
def example_usage_sync():
    pipeline = UnifiedImageSearchPipeline(
        es_index="based_products_image_hash",
        api_key="your-api-key-here",
        base_url="https://turbo.torob.com/v1",
        temperature=0.1,
        n_candidates=100,
        top_k_layer2=10,
    )

    user_image_b64 = "your-base64-image-string-here"

    # Use sync wrapper when already in an event loop
    best_match_key = search_sync(pipeline, user_image_b64)
    print(f"Best matching product: {best_match_key}")


if __name__ == "__main__":
    asyncio.run(example_usage_async())
