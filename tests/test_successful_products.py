"""
Test cases for products that currently succeed (score 1.0).
These tests must continue to pass after search logic modifications.

Configuration:
- Set USE_API_CLIENT=true environment variable to test via HTTP API instead of direct function calls
- This allows using Test Explorer UI while testing the Docker container
"""

import pytest
import re
import os
from typing import Dict, Any, List, Optional

# Choose between direct function calls or HTTP API calls based on environment variable
USE_API_CLIENT = os.getenv("USE_API_CLIENT", "false").lower() in (
    "true",
    "1",
    "yes",
    "on",
)

if USE_API_CLIENT:
    from tests.api_client import build_chat_response_via_api as build_chat_response

    print("🌐 Using HTTP API client for tests (Docker container must be running)")
else:
    from app.services.chat_logic import build_chat_response

    print("🔧 Using direct function calls for tests")


class TestSuccessfulProducts:
    """Test products that currently return score 1.0 - these must continue working."""

    def test_ping_sanity_check(self):
        """Test ID: t635 - Basic ping test"""
        messages = [{"type": "text", "content": "ping"}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] == "pong"
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_return_base_random_key_specific(self):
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

    def test_return_member_random_key_specific(self):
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

    def test_modern_wall_clock_model_122(self):
        """Test ID: t178 - Modern wall clock product search"""
        request_text = "سلام، من به دنبال خرید ساعت دیواری مدرن فلزی سایز 60 مدل 122 هستم. (پس کرایه) اگر موجود دارید لطفا راهنمایی کنید. ممنون."
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is None
        assert result["base_random_keys"] == ["vbptlg"]
        assert result["member_random_keys"] is None

    def test_rug_density_yasi(self):
        """Test ID: t604 - Rug density inquiry"""
        request_text = (
            "تراکم قالی فرش 1200 شانه برجسته نقشه برکه زمینه یاسی - 12 متری چقدر است؟"
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Accept any response that contains the numeric density '3600'
        assert result["message"] is not None
        assert "3600" in result["message"]
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_min_price_xiaomi_f628s(self):
        """Test ID: t771 - Minimum price query for Xiaomi humidifier F628S"""
        request_text = (
            "کمترین قیمت برای دستگاه بخور سرد شیائومی مدل F628S ظرفیت ۵ لیتر چقدر است؟"
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] == "2500000"
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_count_stores_airfryer_2044bt(self):
        """Test ID: t780 - Count shops with airfryer 2044BT"""
        request_text = (
            "چند فروشگاه هواپز کن مدل 2044BT ظرفیت ۸ لیتر با گارانتی موجود دارند؟"
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] == "2"
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_average_price_silvercrest_nf1923_qom(self):
        """Test ID: t835 - Average price for Silver Crest NF-1923 in Qom"""
        request_text = (
            "قیمت متوسط خردکن سیلور کرست مدل NF-1923 تیغه تیتانیومی در شهر قم چقدر است؟"
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] == "1850000"
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_rug_area_diamond_silver(self):
        """Test ID: t866 - Rug area for Diamond Silver 1200"""
        request_text = "می‌خواستم بپرسم اندازه و متراژ فرش طلایی جدید الماس سیلور 1200 شانه چقدر است؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Only accept the exact expected phrase or a numeric '6 متر' (Latin '6' or Persian '۶')
        assert result["message"] is not None
        msg = result["message"]
        expected_phrase = "متراژ فرش 6 متر است"
        # Accept either the exact phrase or a numeric 6 (Latin or Persian) followed by 'متر'
        if expected_phrase not in msg:
            if not re.search(r"(?:6|\u06F6)\s*متر", msg):
                raise AssertionError(
                    f"unexpected rug area message: {msg!r}; expected 6 متر"
                )
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_chandelier_material_a3891(self):
        """Test ID: t872 - Material for chandelier A3891"""
        request_text = (
            "آیا لوستر اتاق کودک طرح love کد A3891 به طور خاص از چه جنسی ساخته شده است؟"
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Accept responses that mention the material 'پارچه' (fabric)
        assert result["message"] is not None
        assert "پارچه" in result["message"]
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_item_condition_box_60l(self):
        """Test ID: t313 - Item condition for 60L box"""
        request_text = "آیا محصول باکس 60لیتری سایز همه مدل سایز - نارنجی / ۱۰اینچ به صورت نو موجود است یا دست دوم؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)
        # Accept slight variations in phrasing as long as the response indicates "نو" (new)
        assert result["message"] is not None
        assert ("محصول به صورت نو موجود است" in result["message"]) or (
            "نو" in result["message"]
        )
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_min_price_clothes_rack_d104(self):
        """Test ID: t475 - Minimum price for clothes rack D104"""
        request_text = "حداقل قیمت در این پایه رخت اویزجاکفشی مدل D104 چقدر است؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] == "15500000"
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_count_stores_general_ge9845(self):
        """Test ID: t834 - Count stores for General juicer GE9845"""
        request_text = (
            "آبمیوه گیری جنرال مدل GE9845 چند کاره: این پایه چند فروشگاه با ضمانت دارد؟"
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] == "1"
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_refrigerant_pakshoma_mpf18ch(self):
        """Test ID: t828 - Refrigerant type for Pakshoma MPF 18CH"""
        request_text = (
            "ویژگی مبرد کولر گازی پاکشوما مدل MPF 18CH با ظرفیت ۱۸ هزار چیست؟"
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Accept any response that contains 'R 410 A' (case-insensitive)
        assert result["message"] is not None
        assert re.search(r"r\s*410\s*a", result["message"], re.IGNORECASE)
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_product_condition_dawo_board_r15(self):
        """Test ID: t829 - Product condition for Daewoo board R15"""
        request_text = (
            'سلام، می‌خواستم درباره وضعیت محصول "برد یخچال فریزر دوو مدل R15" اطلاعاتی'
            " بگیرم. آیا این محصول نو است یا خیر؟"
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Accept responses that indicate the product is new by containing the word 'نو'
        assert result["message"] is not None
        assert "نو" in result["message"]
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_material_bar_table_dbp99(self):
        """Test ID: t830 - Material inquiry for bar table DBP99"""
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

    def test_capacity_ceramic_mug_coffee_gauge(self):
        """Test ID: t831 - Capacity inquiry for ceramic mug"""
        request_text = (
            "لطفاً درباره ظرفیت ماگ سرامیکی دسته رنگی طرح نشانگر سوخت – Coffee Fuel Gauge –"
            " اطلاعات بیشتری بدهید و بفرمایید که این ماگ چه ظرفیتی دارد؟"
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Accept responses that contain the numeric value '325' (e.g., "0.325" or Persian digits)
        assert result["message"] is not None
        assert "325" in result["message"]
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_product_condition_handmade_roulette(self):
        """Test ID: t832 - Condition for handmade ceramic dish"""
        request_text = (
            'آیا می‌توانید به من بگویید که وضعیت محصول "رولت خوری دست ساز سرامیکی رودخانه"'
            " از نظر نو یا دست دوم بودن چگونه است؟"
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        # Accept slight variations as long as the response indicates "نو" (new)
        assert result["message"] is not None
        assert "نو" in result["message"]
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_count_stores_chandelier_001(self):
        """Test ID: t833 - Count stores for chandelier 001"""
        request_text = (
            "لطفاً بگویید لوستر 001 - دیوارکوب تک شاخه در چند فروشگاه با گارانتی"
            " موجود است؟"
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] == "0"
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_kitchen_carpet_velvet_code_04(self):
        """Test ID: t140 - Kitchen velvet carpet with brake code 04"""
        request_text = (
            "من دنبال فرشینه مخمل با ترمزگیر و عرض ۱ متر، طرح آشپزخانه با کد ۰۴ هستم."
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is None
        assert result["base_random_keys"] == ["uqhxmu"]
        assert result["member_random_keys"] is None

    def test_tesla_coffee_table_material(self):
        """Test ID: t347 - Tesla coffee table material inquiry"""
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

    def test_stone_marquetry_painting_warranty_count(self):
        """Test ID: t999 - Stone marquetry painting warranty shop count"""
        request_text = "در محصول تابلو معرق سنگ طبیعی سایز ۱.۶ متر طرح ۹، چند عضو آن را با گارانتی عرضه می‌کنند؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] == "0"
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_tile_painting_puzzle_min_price(self):
        """Test ID: t998 - Tile painting puzzle minimum price"""
        request_text = "حداقل قیمت در این پایه برای تابلو کاشی طرح دیوارکوب پازلی مجموعه 2 عددی چقدر است؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] == "1941939"
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None


def run_successful_products_tests():
    """Utility function to run all successful product tests and return results."""
    test_instance = TestSuccessfulProducts()
    results = []

    test_methods = [
        ("ping_sanity_check", test_instance.test_ping_sanity_check),
        (
            "return_base_random_key_specific",
            test_instance.test_return_base_random_key_specific,
        ),
        (
            "return_member_random_key_specific",
            test_instance.test_return_member_random_key_specific,
        ),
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
