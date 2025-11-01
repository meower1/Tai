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

    @staticmethod
    def _assert_has_product_table(result: Dict[str, Any], expected_ids: List[str]) -> None:
        message = result.get("message")
        assert message, "Expected markdown table message for product lookup"
        assert result.get("message_format") == "markdown_table"
        assert "محصولات پیدا شده بر اساس میزان دقت" in message
        assert "| ردیف |" in message
        assert "| نام محصول |" in message
        assert "| شناسه محصول |" in message
        for product_id in expected_ids:
            assert (
                product_id in message
            ), f"Expected product id {product_id!r} to appear in markdown table"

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

        self._assert_has_product_table(result, ["amrdye"])
        assert result["base_random_keys"] == ["amrdye"]
        assert result["member_random_keys"] is None

    def test_painting_gift_product(self):
        """Test ID: t116 - Art painting product search"""
        request_text = "من دنبال خرید تابلو نقاشی هدیه هنری مدل G0231 هستم."
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        self._assert_has_product_table(result, ["swokwl"])
        assert result["base_random_keys"] == ["swokwl"]
        assert result["member_random_keys"] is None

    def test_flower_bag_product(self):
        """Test ID: t122 - Flower bag product search"""
        request_text = (
            "درخواست محصول فلاور بگ شامل رز سفید، آفتابگردان، عروس و ورونیکا."
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        self._assert_has_product_table(result, ["qamhdc"])
        assert result["base_random_keys"] == ["qamhdc"]
        assert result["member_random_keys"] is None

    def test_curtain_with_code_w4838(self):
        """Test ID: t143 - Curtain with specific code"""
        request_text = "پرده با طرح چتر و برج ایفل و کد W4838 را می‌خواستم."
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        self._assert_has_product_table(result, ["igjrwb"])
        assert result["base_random_keys"] == ["igjrwb"]
        assert result["member_random_keys"] is None

    def test_tv_wall_mount_f3010(self):
        """Test ID: t146 - TV wall mount product"""
        request_text = "من به پایه دیواری مدلی برایت F3010 که مناسب تلویزیون‌های سایز ۱۷ تا ۵۵ اینچ باشد، نیاز دارم."
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        self._assert_has_product_table(result, ["ldjdre"])
        assert result["base_random_keys"] == ["ldjdre"]
        assert result["member_random_keys"] is None

    def test_three_seat_bench(self):
        """Test ID: t92 - Three-seat waiting bench"""
        request_text = "سلام. لطفاً پاف نیمکت انتظار سه نفره با ستون‌بندی اسفنج مبلی و رنگ‌بندی مختلف را که امکان ارسال به سراسر ایران دارد، برای من تهیه کنید. متشکرم."
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        self._assert_has_product_table(result, ["qiugsm"])
        assert result["base_random_keys"] == ["qiugsm"]
        assert result["member_random_keys"] is None

    def test_kids_room_carpet_8101(self):
        """Test ID: t167 - Kids room 3D carpet with code 8101"""
        request_text = (
            "لطفاً فرش اتاق کودک و نوجوان طرح ۳ بعدی با کد ۸۱۰۱ را برای من بیابید."
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        self._assert_has_product_table(result, ["fbqlhy"])
        assert result["base_random_keys"] == ["fbqlhy"]
        assert result["member_random_keys"] is None

    def test_modern_wall_clock_model_122(self):
        """Test ID: t178 - Modern wall clock product search"""
        request_text = "سلام، من به دنبال خرید ساعت دیواری مدرن فلزی سایز 60 مدل 122 هستم. (پس کرایه) اگر موجود دارید لطفا راهنمایی کنید. ممنون."
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        self._assert_has_product_table(result, ["vbptlg"])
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

        # Accept any response message that contains the numeral 2
        assert result["message"] is not None
        # Check for Latin '2' or Persian '۲'
        assert ("2" in result["message"]) or ("\u06f2" in result["message"])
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

        assert result["message"] is not None
        assert "6" in result["message"]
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

        assert "1" in result["message"]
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

        assert result["message"] is not None
        assert "0" in result["message"]
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_kitchen_carpet_velvet_code_04(self):
        """Test ID: t140 - Kitchen velvet carpet with brake code 04"""
        request_text = (
            "من دنبال فرشینه مخمل با ترمزگیر و عرض ۱ متر، طرح آشپزخانه با کد ۰۴ هستم."
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        self._assert_has_product_table(result, ["uqhxmu"])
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

        assert result["message"] is not None
        assert "0" in result["message"]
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

    # === Additional Successful Test Cases ===

    def test_tv_table_paniz_white_brown(self):
        """Test ID: t167-140d3df9 - TV table Paniz with white and brown color"""
        request_text = "سلام، لطفاً میز تلویزیون مدل پانیذ با رنگ سفید و قهوه‌ای روشن را برای من پیدا کنید."
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        self._assert_has_product_table(result, ["gkmqoy"])
        assert result["base_random_keys"] == ["gkmqoy"]
        assert result["member_random_keys"] is None

    def test_mens_sneakers_a68(self):
        """Test ID: t146-4cb85a23 - Men's sport shoes model a68"""
        request_text = "می‌خواهم کفش اسپرت بندی مردانه مدل a68 را تهیه کنم."
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        self._assert_has_product_table(result, ["nmgxhw"])
        assert result["base_random_keys"] == ["nmgxhw"]
        assert result["member_random_keys"] is None

    def test_smart_watch_haino_teko_h41(self):
        """Test ID: t140-2ca0ba11 - Smart watch Haino Teko H41"""
        request_text = "می‌خواستم ساعت هوشمند Haino Teko مدل H41 را تهیه کنم."
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        self._assert_has_product_table(result, ["fymxlu"])
        assert result["base_random_keys"] == ["fymxlu"]
        assert result["member_random_keys"] is None

    def test_multi_cooker_bosch_fx06(self):
        """Test ID: t143-28b5111c - Bosch multi cooker 21-function FX-06"""
        request_text = "لطفاً مولتی کوکر ۲۱ کاره بوش مدل FX-06 را برای من پیدا کنید."
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        self._assert_has_product_table(result, ["hkykiz"])
        assert result["base_random_keys"] == ["hkykiz"]
        assert result["member_random_keys"] is None

    def test_eco_sport_shoes(self):
        """Test ID: t122-37671f8a - Men's sport shoes eco model"""
        request_text = "لطفاً کفش ورزشی مردانه مدل اکو را برای من پیدا کنید."
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        self._assert_has_product_table(result, ["sbdjif"])
        assert result["base_random_keys"] == ["sbdjif"]
        assert result["member_random_keys"] is None

    def test_panasonic_meat_grinder_mkg1500p(self):
        """Test ID: t113-82185809 - Panasonic meat grinder MK-G1500P"""
        request_text = "می‌خواهم چرخ گوشت پاناسونیک MK-G1500P را تهیه کنم."
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        self._assert_has_product_table(result, ["nczrln"])
        assert result["base_random_keys"] == ["nczrln"]
        assert result["member_random_keys"] is None

    def test_xiaomi_hair_dryer_soocas_h3s(self):
        """Test ID: t116-dbae27d9 - Xiaomi hair dryer Soocas H3S"""
        request_text = "لطفاً سشوار شیائومی مدل Soocas H3S را برای من پیدا کنید."
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        self._assert_has_product_table(result, ["qbmzjp"])
        assert result["base_random_keys"] == ["qbmzjp"]
        assert result["member_random_keys"] is None

    def test_karaja_pressure_cooker_prato_4l(self):
        """Test ID: t137-0e836e02 - Karaja pressure cooker Prato 4L"""
        request_text = (
            "سلام، می‌خواستم زودپز روگازی کاراجا مدل پراتو سایز ۴ لیتر را تهیه کنم."
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        self._assert_has_product_table(result, ["cyxnjx"])
        assert result["base_random_keys"] == ["cyxnjx"]
        assert result["member_random_keys"] is None

    def test_bedsheet_cover_galaxy_design(self):
        """Test ID: t771-af28dba9 - Galaxy design 3D single bedsheet cover material"""
        request_text = "جنس روکش روتختی یکنفره سه بعدی طرح کهکشان چیست؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is not None
        assert "میکرو" in result["message"]
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_multi_cooker_bosch_fx06_weight(self):
        """Test ID: t866-de9b1a23 - Bosch multi cooker FX-06 weight"""
        request_text = "لطفاً وزن مولتی کوکر ۲۱ کاره بوش مدل FX-06 را به من بگویید."
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is not None
        assert "4500" in result["message"]
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_bedsheet_set_diamond_max_price(self):
        """Test ID: t377-1b8040a7 - Maximum price for diamond design bedsheet set"""
        request_text = (
            'بیشترین قیمت محصول پایه "ست روتختی دونفره ۱۰ تکه طرح لوزی" چقدر است؟'
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] == "8900000"
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_karaja_pressure_cooker_power_consumption(self):
        """Test ID: t998-1ea42b03 - Karaja pressure cooker power consumption"""
        request_text = (
            "لطفاً بگویید توان مصرفی زودپز روگازی کاراجا مدل پراتو سایز ۴ لیتر چقدر است؟"
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is not None
        assert "توان مصرفی ندارد" in result["message"]
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_mens_sneakers_1024_seller_count(self):
        """Test ID: t316-b5f093a3 - Count sellers for men's sneakers 1024"""
        request_text = 'تعداد فروشندگان محصول "کتونی بندی مردانه مدل 1024" چند نفر است؟'
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] == "4"
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_mens_leather_shoes_109_top_seller(self):
        """Test ID: t340-d14782c5 - Top rated seller for men's leather shoes 109"""
        request_text = 'در بین فروشندگان "کفش راحتی مردانه مدل چرم طبیعی کد 109"، کدام فروشگاه بالاترین امتیاز را دارد؟'
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] == "کفش نمونه"
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_panasonic_meat_grinder_warranty(self):
        """Test ID: t828-a26b6dda - Panasonic meat grinder warranty"""
        request_text = "آیا چرخ گوشت پاناسونیک MK-G1500P گارانتی دارد؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is not None
        assert "گارانتی" in result["message"] and "آژند سرویس" in result["message"]
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_korkmaz_kettle_teapot_capacity(self):
        """Test ID: t844-aa19e4cd - Korkmaz kettle teapot capacity"""
        request_text = (
            "ظرفیت کتری در محصول کتری و قوری کرکماز مدل درپا کد A193 چقدر است؟"
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] == "2 لیتر"
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_smart_watch_t800_body_material(self):
        """Test ID: t787-0c78f9c5 - Smart watch T800 Ultra body material"""
        request_text = "لطفاً بگویید جنس بدنه ساعت هوشمند مدل t800 ultra چیست؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is not None
        assert "آلومینیوم" in result["message"]
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_portable_blender_ql603_blade_material(self):
        """Test ID: t824-875e2a66 - Portable blender QL-603 blade material"""
        request_text = "جنس تیغه در مخلوط کن و اسموتی ساز قابل حمل مدل QL-603 چیست؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is not None
        assert "استیل ضد زنگ" in result["message"]
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_hair_straightener_by605_body_material(self):
        """Test ID: t830-187598fb - Hair straightener BY-605 body material"""
        request_text = "لطفاً بگویید جنس بدنه اتو مو و فر کننده ۲ کاره مدل BY-605 چیست؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is not None
        assert "پلاستیک مقاوم" in result["message"]
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_smart_watch_t800_call_capability(self):
        """Test ID: t942-d84256a6 - Smart watch T800 Ultra call capability"""
        request_text = "آیا ساعت هوشمند مدل t800 ultra قابلیت مکالمه دارد؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is not None
        assert "قابلیت مکالمه دارد" in result["message"]
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_smart_watch_t800_tehran_seller(self):
        """Test ID: t482-eb7d9ae6 - Smart watch T800 Ultra Tehran seller"""
        request_text = 'در بین فروشندگان "ساعت هوشمند مدل t800 ultra"، کدام فروشگاه در شهر تهران قرار دارد؟'
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] == "فناوری نترو"
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_iphone_13ch_cheapest_seller(self):
        """Test ID: t492-973dc8b2 - iPhone 13 CH cheapest seller"""
        request_text = 'در بین فروشندگان "گوشی موبایل اپل مدل iPhone 13 CH"، کدام فروشگاه کمترین قیمت را دارد؟'
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] == "آرین دیجیتال"
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_smart_watch_w26_plus_mashhad_count(self):
        """Test ID: t347-7e0a7085 - Smart watch W26 Plus Mashhad sellers count"""
        request_text = 'در بین فروشندگان "ساعت هوشمند مدل W26 plus"، چند فروشگاه در شهر مشهد وجود دارند؟'
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] == "1"
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_womens_sandals_nela_warranty_count(self):
        """Test ID: t313-ecd769ba - Women's sandals Nela warranty count"""
        request_text = (
            'چند فروشگاه برای پایه "صندل زنانه مدل nela رنگ کرم" ضمانت ترب دارند؟'
        )
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] == "1"
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_xiaomi_hair_dryer_body_material(self):
        """Test ID: t876-a36eb5f7 - Xiaomi Soocas H3S hair dryer body material"""
        request_text = "لطفاً بگویید جنس بدنه سشوار شیائومی مدل Soocas H3S چیست؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is not None
        assert "آلیاژ آلومینیوم" in result["message"]
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_espresso_maker_smeg_ecf02_tehran_count(self):
        """Test ID - Espresso maker SMEG ECF02 Tehran count"""
        request_text = "تعداد فروشگاه‌های موجود در شهر تهران برای خرید اسپرسوساز اسمگ مدل ECF02 با ظرفیت ۱.۱ لیتر و رنگ آبی پاستیلی چقدر است؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] == "9"
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_wallpaper_titanium_patterned_shop_count(self):
        """Test ID - Wallpaper titanium patterned shop count"""
        request_text = "این پایگاه کاغذ دیواری تیتانیوم طرح رگه‌دار پتینه سفید کد ۱۱۰۰۸ چند فروشگاه دارد؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] == "12"
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_rug_modern_patina_background_colors(self):
        """Test ID - Modern patina rug background colors"""
        request_text = "لطفاً می‌توانید بفرمایید که رنگ پس‌زمینهٔ فرش ماشینی مدرن و پتینه کد 40108sn نقره ای سرمه ای فرش سیزان شامل چه رنگ‌هایی است؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is not None
        assert all(color in result["message"] for color in ["طوسی", "فیلی", "نقره ای"])
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_chandelier_liner_molecular_material(self):
        """Test ID - Chandelier liner molecular material"""
        request_text = "آیا می‌توانید اطلاعاتی درباره جنس لوستر لاینر مولکولی هفت شعله | مناسب آشپزخانه مدل خطی | کد ML-73 | برند رومالوستر به من بدهید؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is not None
        assert "پروفیل" in result["message"]
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    def test_coffee_table_emeraldis_j131_material(self):
        """Test ID - Coffee table Emeraldis J131 material"""
        request_text = "میز جلو مبلی اسمردیس مدل J131 از چه موادی ساخته شده است؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is not None
        assert "ملامینه" in result["message"]
        assert result["base_random_keys"] is None
        assert result["member_random_keys"] is None

    # === Scenario 5 Comparison Tests ===

    def test_comparison_sneakers_j1929_vs_eco(self):
        """Test ID: t1045-242426a6 - Compare sneakers J-1929 vs Eco for daily use"""
        request_text = 'با توجه به ویژگی‌های موجود، کدام یک از دو محصول "کتونی مردانه مدل J-1929" با کد "vhhqcg" یا "کفش ورزشی مردانه مدل اکو" با کد "sbdjif" برای استفاده روزمره مناسب‌تر است؟'
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is not None
        assert "sbdjif" in result["message"]
        assert "PU" in result["message"]
        assert result["base_random_keys"] == ["sbdjif"]
        assert result["member_random_keys"] is None

    def test_comparison_led_lights_humid_environment(self):
        """Test ID: t1172-3bf283d4 - Compare LED lights for humid environments"""
        request_text = 'کدام محصول برای استفاده در محیط‌های مرطوب مانند حمام مناسب‌تر است: "چراغ ال ای دی ۱۰ وات مدل حبابی" با کد "dwwqtw" یا "چراغ دیواری مدل شعاعی" با کد "ufrorw"؟'
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is not None
        assert "ufrorw" in result["message"]
        assert "IP65" in result["message"]
        assert result["base_random_keys"] == ["ufrorw"]
        assert result["member_random_keys"] is None

    def test_comparison_bedsheets_fabric_difference(self):
        """Test ID: t1162-195ca14f - Compare bedsheets fabric difference"""
        request_text = 'کدام یک از محصولات "روتختی یکنفره سه بعدی طرح کهکشان" با کد "khgqtf" و "روتختی دو نفره طرح برگ‌های پاییزی" با کد "gkvjsc" از نظر جنس پارچه با هم متفاوت هستند؟'
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is not None
        assert "میکرو" in result["message"] and "کتان" in result["message"]
        assert result["base_random_keys"] == ["khgqtf", "gkvjsc"]
        assert result["member_random_keys"] is None

    def test_comparison_himalaya_refrigerators_colors(self):
        """Test ID - Compare Himalaya refrigerators for color variety"""
        request_text = 'از بین یخچال فریزر هیمالیا مدل FIVE MODE ظرفیت ۲۲ فوت هومباردار با شناسه "faddzl" و یخچال فریزر هیمالیا مدل کمبی 530 هوم بار با شناسه "nkepsf"، کدام رنگ‌های موجود بیشتری جهت انطباق با سبک‌های مختلف آشپزخانه دارد؟'
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is not None
        assert "nkepsf" in result["message"]
        assert "نقره‌ای" in result["message"] and "سفید" in result["message"]
        assert result["base_random_keys"] == ["nkepsf"]
        assert result["member_random_keys"] is None

    def test_comparison_gplus_refrigerators_capacity(self):
        """Test ID - Compare G-Plus refrigerators for large families"""
        request_text = "کدام یک از یخچال فریزر کمبی جی‌ پلاس مدل M5320 یا یخچال فریزر جی پلاس مدل GRF-P5325 برای خانواده‌های پرجمعیت مناسب‌تر است؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is not None
        assert "GRF-P5325" in result["message"]
        assert "32 فوت" in result["message"]
        assert result["base_random_keys"] == ["zritaz"]
        assert result["member_random_keys"] is None

    def test_comparison_korsi_blankets_warranty(self):
        """Test ID - Compare Korsi blankets warranty availability"""
        request_text = "محصول 'لحاف کرسی دست دوز ترمه طرح نسترن رنگ زرشکی' با شناسه \"iushix\" و 'لحاف کرسی دست دوز ترمه آبی طرح نسترن کد 119807 Lahaf' از نظر در دسترس بودن گارانتی در شهرهای مختلف را مقایسه کنید. کدام یک گزینه بهتری است؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is not None
        assert "yfmqhv" in result["message"]
        assert "3 شهر" in result["message"]
        assert result["base_random_keys"] == ["yfmqhv"]
        assert result["member_random_keys"] is None

    def test_comparison_spice_jars_piece_count(self):
        """Test ID - Compare spice jars piece count"""
        request_text = 'برای مقایسه، کدام یک از محصولات "جا ادویه شیشه ای با درب چوبی و استند نردبانی" با شناسه "gouchy" و "جا ادویه مک کارتی استند چوبی" با شناسه "uhqmhb" از نظر تعداد تکه‌ها بیشتر است؟'
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is not None
        assert "uhqmhb" in result["message"]
        assert "18 تکه" in result["message"]
        assert result["base_random_keys"] == ["uhqmhb"]
        assert result["member_random_keys"] is None

    def test_comparison_gplus_tvs_high_resolution(self):
        """Test ID - Compare G-Plus TVs for high resolution content"""
        request_text = "کدام یک از این تلویزیون‌ها برای تماشای محتوای با وضوح بالا مناسب‌تر است؟ تلویزیون جی پلاس مدل PH514N سایز ۵۰ اینچ یا تلویزیون جی پلاس GTV-50RU766S سایز ۵۰ اینچ"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is not None
        assert "GTV-50RU766S" in result["message"]
        assert "Ultra HD 4K" in result["message"]
        assert result["base_random_keys"] == ["lnfjzl"]
        assert result["member_random_keys"] is None

    def test_comparison_lg_tvs_authenticity(self):
        """Test ID - Compare LG TVs authenticity"""
        request_text = 'این دو تلویزیون ال جی NANO75 سایز ۵۰ اینچ Ultra HD 4K LED و تلویزیون ال جی مدل UT80006 سایز ۵۰ اینچ Ultra HD 4K LED با شناسه "dmsmlc" از لحاظ اصالت محصول چگونه با یکدیگر مقایسه می‌شوند؟ کدام یک اصالت بیشتری دارد؟'
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is not None
        assert "qqqodk" in result["message"]
        assert "اصل" in result["message"]
        assert result["base_random_keys"] == ["qqqodk"]
        assert result["member_random_keys"] is None

    def test_comparison_flower_pots_city_availability(self):
        """Test ID - Compare flower pots city availability"""
        request_text = "کدام محصول بین 'گلدون کنار سالنی سه سایزی طرح راش' - شناسه \"dzpdls\" - و 'گلدان شیشه‌ای لب طلایی مدل گلوریا سایز ۷۰ سانتی' در تعداد بیشتری از شهرها موجود است؟"
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is not None
        assert "dzpdls" in result["message"]
        assert "2 شهر" in result["message"]
        assert result["base_random_keys"] == ["dzpdls"]
        assert result["member_random_keys"] is None

    def test_comparison_sewing_machines_mashhad_price(self):
        """Test ID - Compare sewing machines average price in Mashhad"""
        request_text = 'در مقایسه بین "چرخ خیاطی ژانومه دیجیتال (۱۲مدل دوخت) جا دکمه اتومات مدلSchone" و "چرخ خیاطی ژانومه مدل Juki 9800 اتوماتیک" کدامیک از نظر قیمت متوسط در مشهد بهتر است؟'
        messages = [{"type": "text", "content": request_text}]
        result = build_chat_response("test_chat", messages)

        assert result["message"] is not None
        assert "Juki 9800" in result["message"]
        assert "9000000" in result["message"]
        assert result["base_random_keys"] == ["lvdxvs"]
        assert result["member_random_keys"] is None


def run_successful_products_tests():
    """Utility function to run all successful product tests and return results."""
    test_instance = TestSuccessfulProducts()
    results = []

    # Get all test methods dynamically
    test_methods = []
    for attr_name in dir(test_instance):
        if attr_name.startswith("test_") and callable(
            getattr(test_instance, attr_name)
        ):
            test_methods.append((attr_name, getattr(test_instance, attr_name)))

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
