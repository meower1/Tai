"""
Test cases for products that currently succeed (score 1.0) - API Version.
These tests call the HTTP API endpoint instead of the function directly.
This allows running tests locally while testing the Docker container.

Prerequisites: Docker container must be running (docker compose up -d)
"""

import pytest
import re
from typing import Dict, Any, List, Optional
from tests.api_client import build_chat_response_via_api as build_chat_response


class TestSuccessfulProductsAPI:
    """Test products that currently return score 1.0 via HTTP API - these must continue working."""

    @staticmethod
    def _assert_has_product_table(result: Dict[str, Any], expected_ids: List[str]) -> None:
        message = result.get("message")
        assert message, "Expected markdown table message for API product lookup"
        assert result.get("message_format") == "markdown_table"
        assert "محصولات پیدا شده بر اساس میزان دقت" in message
        assert "| ردیف |" in message
        for product_id in expected_ids:
            assert (
                product_id in message
            ), f"Expected product id {product_id!r} to appear in markdown table"

    def test_ping_sanity_check_api(self):
        """Test ID: t635 - Basic ping test via API"""
        messages = [{"type": "text", "content": "ping"}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] == "pong"
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_kitchen_carpet_velvet_code_04_api(self):
        """Test ID: t140 - Kitchen velvet carpet with brake code 04 via API"""
        request_text = (
            "من دنبال فرشینه مخمل با ترمزگیر و عرض ۱ متر، طرح آشپزخانه با کد ۰۴ هستم."
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        self._assert_has_product_table(result, ["uqhxmu"])
        assert result["base_random_keys"] == ["uqhxmu"]
        assert result["member_random_keys"] is None

    def test_tesla_coffee_table_material_api(self):
        """Test ID: t347 - Tesla coffee table material inquiry via API"""
        request_text = (
            "آیا می‌توانید بگویید جنس میز جلومبلی مدل تسلا از چه موادی ساخته شده است؟"
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Accept responses that mention MDF material (case-insensitive)
        assert result["message"] is not None
        assert re.search(r"(?i)mdf", result["message"])
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_stone_marquetry_painting_warranty_count_api(self):
        """Test ID: t999 - Stone marquetry painting warranty shop count via API"""
        request_text = "در محصول تابلو معرق سنگ طبیعی سایز ۱.۶ متر طرح ۹، چند عضو آن را با گارانتی عرضه می‌کنند؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] == "0"
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_tile_painting_puzzle_min_price_api(self):
        """Test ID: t998 - Tile painting puzzle minimum price via API"""
        request_text = "حداقل قیمت در این پایه برای تابلو کاشی طرح دیوارکوب پازلی مجموعه 2 عددی چقدر است؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] == "1941939"
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_microwave_bimax_product_api(self):
        """Test ID: t113 - Microwave product search via API"""
        request_text = 'سلام، لطفاً محصول "مایکروفر بیمکث مدل Steam Cooker ظرف بخار پز Bimax" را برای من پیدا کنید.'
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        self._assert_has_product_table(result, ["amrdye"])
        assert result["base_random_keys"] == ["amrdye"]
        assert result["member_random_keys"] is None

    def test_material_bar_table_dbp99_api(self):
        """Test ID: t830 - Material inquiry for bar table DBP99 via API"""
        request_text = "آیا میز بار DBP99 از چه جنسی ساخته شده است؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # message should be present and contain 'mdf' in any case
        assert result["message"] is not None
        assert re.search(
            r"(?i)mdf", result["message"]
        ), f"expected case-insensitive 'mdf' in message, got: {result['message']!r}"
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None


def run_api_tests():
    """Utility function to run all API tests and return results."""
    test_instance = TestSuccessfulProductsAPI()
    results = []

    test_methods = [
        ("ping_sanity_check_api", test_instance.test_ping_sanity_check_api),
        (
            "kitchen_carpet_velvet_code_04_api",
            test_instance.test_kitchen_carpet_velvet_code_04_api,
        ),
        (
            "tesla_coffee_table_material_api",
            test_instance.test_tesla_coffee_table_material_api,
        ),
        (
            "stone_marquetry_painting_warranty_count_api",
            test_instance.test_stone_marquetry_painting_warranty_count_api,
        ),
        (
            "tile_painting_puzzle_min_price_api",
            test_instance.test_tile_painting_puzzle_min_price_api,
        ),
        ("microwave_bimax_product_api", test_instance.test_microwave_bimax_product_api),
        (
            "material_bar_table_dbp99_api",
            test_instance.test_material_bar_table_dbp99_api,
        ),
    ]

    for test_name, test_method in test_methods:
        try:
            test_method()
            results.append({"test": test_name, "status": "PASSED", "error": None})
        except Exception as e:
            results.append({"test": test_name, "status": "FAILED", "error": str(e)})

    return results


if __name__ == "__main__":
    print("Running API tests against Docker container...")
    print("Make sure Docker is running: docker compose up -d")

    try:
        results = run_api_tests()

        passed = len([r for r in results if r["status"] == "PASSED"])
        failed = len([r for r in results if r["status"] == "FAILED"])

        print(f"\n=== API TEST RESULTS ===")
        print(f"PASSED: {passed}/{len(results)}")
        print(f"FAILED: {failed}/{len(results)}")

        if failed > 0:
            print("\nFAILED TESTS:")
            for result in results:
                if result["status"] == "FAILED":
                    print(f"  - {result['test']}: {result['error']}")
    except Exception as e:
        print(f"Error running tests: {e}")
        print("Make sure the Docker container is running: docker compose up -d")
