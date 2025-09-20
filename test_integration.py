#!/usr/bin/env python3
"""Test script for integrated search functionality with feature Q&A."""

from search_functionality import search_products
import json


def test_scenario_1():
    query = "سلام. لطفاً پاف نیمکت انتظار سه نفره با ستون‌بندی اسفنج مبلی و رنگ‌بندی مختلف را که امکان ارسال به سراسر ایران دارد، برای من تهیه کنید. متشکرم."
    result = search_products(query)
    print(f"Query: {query}")
    print(f"Result: {json.dumps(result, ensure_ascii=False, indent=2)}")
    print(f"Contains product code: {result.get('contains_product_code')}")
    print(f"Asked extra features: {result.get('asked_extra_features')}")
    print()


# def test_scenario_2():
#     """Test scenario 2: Feature extraction (should return message with feature value)"""
#     print("=== Testing Scenario 2: Feature Extraction ===")
#     query = "عرض پارچه تریکو جودون 1/30 لاکرا گردباف نوریس به رنگ زرد طلایی چقدر است؟"
#     result = search_products(query)
#     print(f"Query: {query}")
#     print(f"Result: {json.dumps(result, ensure_ascii=False, indent=2)}")
#     print(f"Contains product code: {result.get('contains_product_code')}")
#     print(f"Asked extra features: {result.get('asked_extra_features')}")
#     print()


# def test_scenario_3():
#     """Test scenario 3: Pricing queries (should return message with price)"""
#     print("=== Testing Scenario 3: Pricing Queries ===")
#     query = (
#         "کمترین قیمت در این پایه برای گیاه طبیعی بلک گلد بنسای نارگل کد ۰۱۰۸ چقدر است؟"
#     )
#     result = search_products(query)
#     print(f"Query: {query}")
#     print(f"Result: {json.dumps(result, ensure_ascii=False, indent=2)}")
#     print(f"Contains product code: {result.get('contains_product_code')}")
#     print(f"Asked extra features: {result.get('asked_extra_features')}")
#     print()


# def test_feature_question():
#     """Test a simple feature question to verify integration"""
#     print("=== Testing Feature Question ===")
#     query = "این محصول چه رنگی دارد؟"
#     result = search_products(query)
#     print(f"Query: {query}")
#     print(f"Result: {json.dumps(result, ensure_ascii=False, indent=2)}")
#     print(f"Contains product code: {result.get('contains_product_code')}")
#     print(f"Asked extra features: {result.get('asked_extra_features')}")
#     print()


if __name__ == "__main__":
    test_scenario_1()
    # test_scenario_2()
    # test_scenario_3()
    # test_feature_question()
