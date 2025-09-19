"""
Test cases for products that fail due to type casting issues (score 0.0).
These represent edge cases where the system finds products but has output format issues.
"""

import pytest
from typing import Dict, Any, List, Optional
from app.services.chat_logic import build_chat_response


class TestTypeCastingFailures:
    """Test products that currently fail due to type casting - these represent edge cases."""

    def test_cabinet_sink_set_shop_count(self):
        """Test ID: t472 - Cabinet and sink set shop count query"""
        request_text = "این ست کابینت و روشویی دلفین مدل ZN-R13-W-6040 به همراه آینه و باکس در چند فروشگاه موجود است؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Current: returns base_random_keys=['qnqxqj'] but question asks for shop count (number)
        # Should return numeric answer in message field
        print(f"Cabinet set shop count query: {result}")
        print("Expected: Numeric answer about shop count")

    def test_food_processor_shop_count(self):
        """Test ID: t762 - Food processor shop count"""
        request_text = "غذاساز کنوود مدل FDP65: این محصول چند فروشگاه دارد؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Current: returns base_random_keys=['gfrbzp'] but question asks for shop count
        print(f"Food processor shop count: {result}")
        print("Expected: Numeric answer about shop count")

    def test_humidifier_minimum_price(self):
        """Test ID: t771 - Humidifier minimum price query"""
        request_text = (
            "کمترین قیمت برای دستگاه بخور سرد شیائومی مدل F628S ظرفیت ۵ لیتر چقدر است؟"
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Current: returns "pricing system not implemented" message
        # Should return numeric price value
        assert "سیستم قیمت‌یابی هنوز پیاده‌سازی نشده است." in result["message"]
        print(f"Humidifier minimum price: {result}")

    def test_tea_maker_average_price_qom(self):
        """Test ID: t774 - Tea maker average price in Qom"""
        request_text = "قیمت متوسط چای ساز بوش مدل PB-78TS ظرفیت ۲.۵ لیتر با کتری پیرکس در شهر قم چقدر است؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Current: returns "pricing system not implemented" message
        assert "سیستم قیمت‌یابی هنوز پیاده‌سازی نشده است." in result["message"]
        print(f"Tea maker average price in Qom: {result}")

    def test_chopper_average_price_qom(self):
        """Test ID: t787 - Food chopper average price in Qom"""
        request_text = (
            "قیمت متوسط خردکن سیلور کرست مدل NF-1923 تیغه تیتانیومی در شهر قم چقدر است؟"
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Current: returns "pricing system not implemented" message
        assert "سیستم قیمت‌یابی هنوز پیاده‌سازی نشده است." in result["message"]
        print(f"Chopper average price in Qom: {result}")

    def test_stone_tableau_warranty_shops(self):
        """Test ID: t482 - Stone tableau warranty shop count"""
        request_text = "چند فروشگاه این تابلو معرق سنگ طبیعی سایز ۱.۶ متر طرح ۹ را با گارانتی عرضه می‌کنند؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Current: returns base_random_keys=['vesnmp'] but question asks for shop count with warranty
        print(f"Stone tableau warranty shops: {result}")
        print("Expected: Numeric answer about warranty shops")

    def test_wall_package_average_price(self):
        """Test ID: t775 - Wall package average price"""
        request_text = "متوسط قیمت پکیج دیواری لورچ مدل آدنا ظرفیت ۳۲ هزار چقدر است؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Current: returns "pricing system not implemented" message
        assert "سیستم قیمت‌یابی هنوز پیاده‌سازی نشده است." in result["message"]
        print(f"Wall package average price: {result}")

    def test_air_fryer_warranty_shops(self):
        """Test ID: t780 - Air fryer warranty shop count"""
        request_text = (
            "چند فروشگاه هواپز کن مدل 2044BT ظرفیت ۸ لیتر با گارانتی موجود دارند؟"
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Current: returns base_random_keys=['kwnaka'] but question asks for warranty shop count
        print(f"Air fryer warranty shops: {result}")
        print("Expected: Numeric answer about warranty shops")

    def test_clothes_hanger_minimum_price(self):
        """Test ID: t475 - Clothes hanger minimum price"""
        request_text = "حداقل قیمت در این پایه رخت اویزجاکفشی مدل D104 چقدر است؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Current: returns "pricing system not implemented" message
        assert "سیستم قیمت‌یابی هنوز پیاده‌سازی نشده است." in result["message"]
        print(f"Clothes hanger minimum price: {result}")

    def test_wall_chandelier_warranty_shops(self):
        """Test ID: t488 - Wall chandelier warranty shop count"""
        request_text = "لطفاً بگویید لوستر 001 - دیوارکوب تک شاخه در چند فروشگاه با گارانتی موجود است؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Current: returns base_random_keys=['ssyxfg'] but question asks for warranty shop count
        print(f"Wall chandelier warranty shops: {result}")
        print("Expected: Numeric answer about warranty shops")

    def test_juicer_warranty_shops(self):
        """Test ID: t765 - Multi-purpose juicer warranty shop count"""
        request_text = (
            "آبمیوه گیری جنرال مدل GE9845 چند کاره: این پایه چند فروشگاه با ضمانت دارد؟"
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Current: returns base_random_keys=['dbgtti'] but question asks for warranty shop count
        print(f"Juicer warranty shops: {result}")
        print("Expected: Numeric answer about warranty shops")

    def test_tile_puzzle_minimum_price(self):
        """Test ID: t492 - Tile puzzle minimum price"""
        request_text = "حداقل قیمت در این پایه برای تابلو کاشی طرح دیوارکوب پازلی مجموعه 2 عددی چقدر است؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Current: returns "pricing system not implemented" message
        assert "سیستم قیمت‌یابی هنوز پیاده‌سازی نشده است." in result["message"]
        print(f"Tile puzzle minimum price: {result}")


def run_type_casting_tests():
    """Utility function to run all type casting failure tests and return results."""
    test_instance = TestTypeCastingFailures()
    results = []

    test_methods = [
        ("cabinet_sink_set_shop_count", test_instance.test_cabinet_sink_set_shop_count),
        ("food_processor_shop_count", test_instance.test_food_processor_shop_count),
        ("humidifier_minimum_price", test_instance.test_humidifier_minimum_price),
        ("tea_maker_average_price_qom", test_instance.test_tea_maker_average_price_qom),
        ("chopper_average_price_qom", test_instance.test_chopper_average_price_qom),
        (
            "stone_tableau_warranty_shops",
            test_instance.test_stone_tableau_warranty_shops,
        ),
        ("wall_package_average_price", test_instance.test_wall_package_average_price),
        ("air_fryer_warranty_shops", test_instance.test_air_fryer_warranty_shops),
        (
            "clothes_hanger_minimum_price",
            test_instance.test_clothes_hanger_minimum_price,
        ),
        (
            "wall_chandelier_warranty_shops",
            test_instance.test_wall_chandelier_warranty_shops,
        ),
        ("juicer_warranty_shops", test_instance.test_juicer_warranty_shops),
        ("tile_puzzle_minimum_price", test_instance.test_tile_puzzle_minimum_price),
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
    print("Running type casting failure tests (capturing current behavior)...")
    results = run_type_casting_tests()

    captured = len([r for r in results if r["status"] == "CURRENT_BEHAVIOR_CAPTURED"])
    failed = len([r for r in results if r["status"] == "FAILED"])

    print(f"\n=== TYPE CASTING FAILURE TEST RESULTS ===")
    print(f"CURRENT BEHAVIOR CAPTURED: {captured}/{len(results)}")
    print(f"TEST FAILURES: {failed}/{len(results)}")

    print("\nThese tests represent queries that need numeric/count responses:")
    print("1. Shop count queries (چند فروشگاه)")
    print("2. Price queries (حداقل قیمت، متوسط قیمت)")
    print("3. Warranty/guarantee shop counts")
    print("4. Location-specific pricing")

    print("\nCurrent issues:")
    print("- Pricing system not implemented")
    print("- Shop counting functionality missing")
    print("- Geographic pricing not supported")
    print("- Warranty information extraction needed")

    if failed > 0:
        print("\nTEST FAILURES:")
        for result in results:
            if result["status"] == "FAILED":
                print(f"  - {result['test']}: {result['error']}")
