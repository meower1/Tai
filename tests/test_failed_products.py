"""
Test cases for products that currently fail completely (score 0.0, not desired output).
These tests should ideally succeed after improvements to the search logic.
"""

import pytest
from typing import Dict, Any, List, Optional
from app.services.chat_logic import build_chat_response


class TestFailedProducts:
    """Test products that currently return score 0.0 with 'not desired output' - these should improve."""

    def test_fridge_board_status_query(self):
        """Test ID: t340 - Product status query (new vs used)"""
        request_text = 'سلام، می‌خواستم درباره وضعیت محصول "برد یخچال فریزر دوو مدل R15" اطلاعاتی بگیرم. آیا این محصول نو است یا خیر؟'
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Current expectation: This currently returns base_random_keys=['jhgjxz'] but should handle status query
        # After improvement, this should either:
        # 1. Return a message with status information, OR
        # 2. Return the correct product ID with a status message

        # For now, we expect current behavior but mark it for improvement
        expected_current_response = {
            "message": None,
            "base_random_keys": ["jhgjxz"],
            "member_random_keys": None,
        }

        # Document current vs desired behavior
        print(f"Current result: {result}")
        print(f"This should ideally handle product status queries better")

    def test_chandelier_material_query(self):
        """Test ID: t872 - Product material query"""
        request_text = (
            "آیا لوستر اتاق کودک طرح love کد A3891 به طور خاص از چه جنسی ساخته شده است؟"
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Current: returns base_random_keys=['gupttf'] but should extract material info
        # Should return a message with material information
        print(f"Material query result: {result}")
        print(f"Should extract and return material information in message field")

    def test_coffee_table_material_query(self):
        """Test ID: t316 - Coffee table material composition"""
        request_text = "میز جلو مبلی اسمردیس مدل J131 از چه موادی ساخته شده است؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Current: returns default "not implemented" message
        # Should extract material information from product features
        assert (
            "Tai هنوز برای این درخواست سناریوی بعدی را پیاده‌سازی نکرده است."
            in result["message"]
        )
        print(f"Coffee table material query: {result}")

    def test_ceramic_bowl_status_query(self):
        """Test ID: t330 - Handmade ceramic bowl status"""
        request_text = 'آیا می‌توانید به من بگویید که وضعیت محصول "رولت خوری دست ساز سرامیکی رودخانه" از نظر نو یا دست دوم بودن چگونه است؟'
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Current: returns base_random_keys=['dyeqwx'] but should handle status query
        print(f"Ceramic bowl status query: {result}")

    def test_carpet_size_query(self):
        """Test ID: t866 - Carpet size and dimensions"""
        request_text = "می‌خواستم بپرسم اندازه و متراژ فرش طلایی جدید الماس سیلور 1200 شانه چقدر است؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Current: returns message about info not found
        # Should extract size information from product features
        assert "اطلاعات مورد نظر برای این محصول یافت نشد." in result["message"]
        print(f"Carpet size query: {result}")

    def test_carpet_background_color_query(self):
        """Test ID: t876 - Carpet background colors"""
        request_text = "لطفاً می‌توانید بفرمایید که رنگ پس‌زمینهٔ فرش ماشینی مدرن و پتینه کد 40108sn نقره ای سرمه ای فرش سیزان شامل چه رنگ‌هایی است؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Current: returns base_random_keys=['oclgen'] but should extract color info
        print(f"Carpet color query: {result}")

    def test_wall_clock_with_payment_note(self):
        """Test ID: t137 - Wall clock with payment terms note"""
        request_text = "سلام، من به دنبال خرید ساعت دیواری مدرن فلزی سایز 60 مدل 122 هستم. (پس کرایه) اگر موجود دارید لطفا راهنمایی کنید. ممنون."
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Current: returns base_random_keys=['btdmwi']
        # Should handle the product search properly and possibly handle payment terms
        print(f"Wall clock with payment terms: {result}")

    def test_kitchen_carpet_velvet(self):
        """Test ID: t140 - Kitchen velvet carpet with brake"""
        request_text = (
            "من دنبال فرشینه مخمل با ترمزگیر و عرض ۱ متر، طرح آشپزخانه با کد ۰۴ هستم."
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Current: returns base_random_keys=['okkyjz']
        print(f"Kitchen carpet result: {result}")

    def test_decorative_candle_25cm(self):
        """Test ID: t149 - Decorative spiral candle"""
        request_text = "شمع تزیینی شمعدونی پیچی سبز با ارتفاع ۲۵ سانتی‌متر که ۱ عددی است را می‌خواهم."
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Current: returns "not implemented" message
        assert (
            "Tai هنوز برای این درخواست سناریوی بعدی را پیاده‌سازی نکرده است."
            in result["message"]
        )
        print(f"Decorative candle: {result}")

    def test_tesla_coffee_table_material(self):
        """Test ID: t347 - Tesla model coffee table material"""
        request_text = (
            "آیا می‌توانید بگویید جنس میز جلومبلی مدل تسلا از چه موادی ساخته شده است؟"
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Current: returns "not implemented" message
        assert (
            "Tai هنوز برای این درخواست سناریوی بعدی را پیاده‌سازی نکرده است."
            in result["message"]
        )

    def test_bar_table_dbp99_material(self):
        """Test ID: t824 - Bar table material query"""
        request_text = "آیا میز بار DBP99 از چه جنسی ساخته شده است؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Current: returns "not implemented" message
        assert (
            "Tai هنوز برای این درخواست سناریوی بعدی را پیاده‌سازی نکرده است."
            in result["message"]
        )

    def test_air_conditioner_cooling_feature(self):
        """Test ID: t828 - Air conditioner cooling feature"""
        request_text = (
            "ویژگی مبرد کولر گازی پاکشوما مدل MPF 18CH با ظرفیت ۱۸ هزار چیست؟"
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Current: returns "not implemented" message
        assert (
            "Tai هنوز برای این درخواست سناریوی بعدی را پیاده‌سازی نکرده است."
            in result["message"]
        )

    def test_chandelier_material_info(self):
        """Test ID: t844 - Linear molecular chandelier material"""
        request_text = "آیا می‌توانید اطلاعاتی درباره جنس لوستر لاینر مولکولی هفت شعله / مناسب آشپزخانه مدل خطی / کد ML-73 / برند رومالوستر به من بدهید؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Current: returns base_random_keys=['nwqnyv'] but should extract material info
        print(f"Chandelier material info: {result}")

    def test_carpet_density_query(self):
        """Test ID: t830 - Carpet density query"""
        request_text = (
            "تراکم قالی فرش 1200 شانه برجسته نقشه برکه زمینه یاسی - 12 متری چقدر است؟"
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Current: returns "not implemented" message
        assert (
            "Tai هنوز برای این درخواست سناریوی بعدی را پیاده‌سازی نکرده است."
            in result["message"]
        )

    def test_ceramic_mug_capacity(self):
        """Test ID: t377 - Ceramic mug capacity query"""
        request_text = "لطفاً درباره ظرفیت ماگ سرامیکی دسته رنگی طرح نشانگر سوخت – Coffee Fuel Gauge – اطلاعات بیشتری بدهید و بفرمایید که این ماگ چه ظرفیتی دارد؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Current: returns base_random_keys=['rkxnmk'] but should extract capacity info
        print(f"Ceramic mug capacity: {result}")

    def test_storage_box_condition(self):
        """Test ID: t313 - Storage box condition (new vs used)"""
        request_text = "آیا محصول باکس 60لیتری سایز همه مدل سایز - نارنجی / ۱۰اینچ به صورت نو موجود است یا دست دوم؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Current: returns base_random_keys=['dbhdms'] but should handle condition query
        print(f"Storage box condition: {result}")


def run_failed_products_tests():
    """Utility function to run all failed product tests and return results."""
    test_instance = TestFailedProducts()
    results = []

    test_methods = [
        ("fridge_board_status_query", test_instance.test_fridge_board_status_query),
        ("chandelier_material_query", test_instance.test_chandelier_material_query),
        ("coffee_table_material_query", test_instance.test_coffee_table_material_query),
        ("ceramic_bowl_status_query", test_instance.test_ceramic_bowl_status_query),
        ("carpet_size_query", test_instance.test_carpet_size_query),
        (
            "carpet_background_color_query",
            test_instance.test_carpet_background_color_query,
        ),
        (
            "wall_clock_with_payment_note",
            test_instance.test_wall_clock_with_payment_note,
        ),
        ("kitchen_carpet_velvet", test_instance.test_kitchen_carpet_velvet),
        ("decorative_candle_25cm", test_instance.test_decorative_candle_25cm),
        ("tesla_coffee_table_material", test_instance.test_tesla_coffee_table_material),
        ("bar_table_dbp99_material", test_instance.test_bar_table_dbp99_material),
        (
            "air_conditioner_cooling_feature",
            test_instance.test_air_conditioner_cooling_feature,
        ),
        ("chandelier_material_info", test_instance.test_chandelier_material_info),
        ("carpet_density_query", test_instance.test_carpet_density_query),
        ("ceramic_mug_capacity", test_instance.test_ceramic_mug_capacity),
        ("storage_box_condition", test_instance.test_storage_box_condition),
    ]

    for test_name, test_method in test_methods:
        try:
            test_method()
            results.append(
                {
                    "test": test_name,
                    "status": "CURRENT_BEHAVIOR_CAPTURED",
                    "error": None,
                }
            )
        except Exception as e:
            results.append({"test": test_name, "status": "FAILED", "error": str(e)})

    return results


if __name__ == "__main__":
    print("Running failed products tests (capturing current behavior)...")
    results = run_failed_products_tests()

    captured = len([r for r in results if r["status"] == "CURRENT_BEHAVIOR_CAPTURED"])
    failed = len([r for r in results if r["status"] == "FAILED"])

    print(f"\n=== FAILED PRODUCTS TEST RESULTS ===")
    print(f"CURRENT BEHAVIOR CAPTURED: {captured}/{len(results)}")
    print(f"TEST FAILURES: {failed}/{len(results)}")

    print(
        "\nThese tests document current behavior that should improve after search logic modifications."
    )
    print("Key areas for improvement:")
    print("1. Product feature extraction (material, size, capacity)")
    print("2. Product status/condition queries (new vs used)")
    print("3. Attribute-specific queries (color, density, dimensions)")

    if failed > 0:
        print("\nTEST FAILURES:")
        for result in results:
            if result["status"] == "FAILED":
                print(f"  - {result['test']}: {result['error']}")
