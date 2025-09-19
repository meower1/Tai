"""
Test cases for products that currently succeed (score 1.0).
These tests must continue to pass after search logic modifications.
"""

import pytest
from typing import Dict, Any, List, Optional
from app.services.chat_logic import build_chat_response


class TestSuccessfulProducts:
    """Test products that currently return score 1.0 - these must continue working."""

    def test_ping_sanity_check(self):
        """Test ID: t635 - Basic ping test"""
        messages = [{"type": "text", "content": "ping"}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] == "pong"
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_return_base_random_key(self):
        """Test ID: t636 - Return specific base random key"""
        messages = [
            {
                "type": "text",
                "content": "return base random key: 994f073c-1ce9-4bc2-8fb3-ac84d298ef54",
            }
        ]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is None
        assert result["base_random_keys"] == ["994f073c-1ce9-4bc2-8fb3-ac84d298ef54"]
        assert result["member_random_keys"] is None

    def test_return_member_random_key(self):
        """Test ID: t637 - Return specific member random key"""
        messages = [
            {
                "type": "text",
                "content": "return member random key: 467f06ca-658e-4cd8-b2f4-f13c62241098",
            }
        ]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is None
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] == ["467f06ca-658e-4cd8-b2f4-f13c62241098"]

    def test_microwave_bimax_product(self):
        """Test ID: t113 - Microwave product search"""
        request_text = 'سلام، لطفاً محصول "مایکروفر بیمکث مدل Steam Cooker ظرف بخار پز Bimax" را برای من پیدا کنید.'
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is None
        assert result["base_random_keys"] == ["amrdye"]
        assert result["member_random_keys"] is None

    def test_painting_gift_product(self):
        """Test ID: t116 - Art painting product search"""
        request_text = "من دنبال خرید تابلو نقاشی هدیه هنری مدل G0231 هستم."
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is None
        assert result["base_random_keys"] == ["swokwl"]
        assert result["member_random_keys"] is None

    def test_flower_bag_product(self):
        """Test ID: t122 - Flower bag product search"""
        request_text = (
            "درخواست محصول فلاور بگ شامل رز سفید، آفتابگردان، عروس و ورونیکا."
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is None
        assert result["base_random_keys"] == ["qamhdc"]
        assert result["member_random_keys"] is None

    def test_curtain_with_code_w4838(self):
        """Test ID: t143 - Curtain with specific code"""
        request_text = "پرده با طرح چتر و برج ایفل و کد W4838 را می‌خواستم."
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is None
        assert result["base_random_keys"] == ["igjrwb"]
        assert result["member_random_keys"] is None

    def test_tv_wall_mount_f3010(self):
        """Test ID: t146 - TV wall mount product"""
        request_text = "من به پایه دیواری مدلی برایت F3010 که مناسب تلویزیون‌های سایز ۱۷ تا ۵۵ اینچ باشد، نیاز دارم."
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is None
        assert result["base_random_keys"] == ["ldjdre"]
        assert result["member_random_keys"] is None

    def test_three_seat_bench(self):
        """Test ID: t92 - Three-seat waiting bench"""
        request_text = "سلام. لطفاً پاف نیمکت انتظار سه نفره با ستون‌بندی اسفنج مبلی و رنگ‌بندی مختلف را که امکان ارسال به سراسر ایران دارد، برای من تهیه کنید. متشکرم."
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is None
        assert result["base_random_keys"] == ["qiugsm"]
        assert result["member_random_keys"] is None

    def test_kids_room_carpet_8101(self):
        """Test ID: t167 - Kids room 3D carpet with code 8101"""
        request_text = (
            "لطفاً فرش اتاق کودک و نوجوان طرح ۳ بعدی با کد ۸۱۰۱ را برای من بیابید."
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is None
        assert result["base_random_keys"] == ["fbqlhy"]
        assert result["member_random_keys"] is None


def run_successful_products_tests():
    """Utility function to run all successful product tests and return results."""
    test_instance = TestSuccessfulProducts()
    results = []

    test_methods = [
        ("ping_sanity_check", test_instance.test_ping_sanity_check),
        ("return_base_random_key", test_instance.test_return_base_random_key),
        ("return_member_random_key", test_instance.test_return_member_random_key),
        ("microwave_bimax_product", test_instance.test_microwave_bimax_product),
        ("painting_gift_product", test_instance.test_painting_gift_product),
        ("flower_bag_product", test_instance.test_flower_bag_product),
        ("curtain_with_code_w4838", test_instance.test_curtain_with_code_w4838),
        ("tv_wall_mount_f3010", test_instance.test_tv_wall_mount_f3010),
        ("three_seat_bench", test_instance.test_three_seat_bench),
        ("kids_room_carpet_8101", test_instance.test_kids_room_carpet_8101),
    ]

    for test_name, test_method in test_methods:
        try:
            test_method()
            results.append({"test": test_name, "status": "PASSED", "error": None})
        except Exception as e:
            results.append({"test": test_name, "status": "FAILED", "error": str(e)})

    return results


if __name__ == "__main__":
    print("Running successful products tests...")
    results = run_successful_products_tests()

    passed = len([r for r in results if r["status"] == "PASSED"])
    failed = len([r for r in results if r["status"] == "FAILED"])

    print(f"\n=== SUCCESSFUL PRODUCTS TEST RESULTS ===")
    print(f"PASSED: {passed}/{len(results)}")
    print(f"FAILED: {failed}/{len(results)}")

    if failed > 0:
        print("\nFAILED TESTS:")
        for result in results:
            if result["status"] == "FAILED":
                print(f"  - {result['test']}: {result['error']}")
