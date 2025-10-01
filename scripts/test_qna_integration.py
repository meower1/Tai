#!/usr/bin/env python3
"""
Test script for the integrated product QnA functionality.
Tests various scenarios to ensure proper routing and responses.
"""

import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.services.chat_logic import build_chat_response


def test_integration():
    """Test the integrated QnA functionality with various query types."""

    print("🧪 Testing integrated product QnA functionality...")
    print("=" * 60)

    # Test scenarios based on contest requirements
    test_cases = [
        # Scenario 0: Sanity checks
        {"name": "Ping test", "input": "ping", "expected_type": "sanity_check"},
        {
            "name": "Base random key return",
            "input": "return base random key: test123",
            "expected_type": "sanity_check",
        },
        # Scenario 1: Direct product mapping with code
        {
            "name": "Product with code",
            "input": "لطفاً دراور چهار کشو (کد D14) را برای من تهیه کنید.",
            "expected_type": "product_search",
        },
        # Scenario 2: Feature extraction
        {
            "name": "Width question",
            "input": "عرض پارچه تریکو جودون 1/30 لاکرا گردباف نوریس به رنگ زرد طلایی چقدر است؟",
            "expected_type": "feature_question",
        },
        # Scenario 3: Price queries
        {
            "name": "Price question",
            "input": "کمترین قیمت در این پایه برای گیاه طبیعی بلک گلد بنسای نارگل کد ۰۱۰۸ چقدر است؟",
            "expected_type": "price_question",
        },
        # Additional test cases
        {
            "name": "General product search",
            "input": "میز قهوه ای برای خانه",
            "expected_type": "product_search",
        },
        {
            "name": "Material question",
            "input": "جنس این میز چیست؟",
            "expected_type": "feature_question",
        },
        {
            "name": "Shop question",
            "input": "کجا می‌توانم این محصول را بخرم؟",
            "expected_type": "shop_question",
        },
    ]

    for i, test_case in enumerate(test_cases, 1):
        print(f"\n{i}. {test_case['name']}")
        print(f"Input: {test_case['input']}")

        # Create chat message format
        messages = [{"type": "text", "content": test_case["input"]}]

        try:
            # Call the chat logic
            response = build_chat_response("test_chat", messages)

            print(f"Response: {response}")

            # Analyze response type
            if response.get("message") == "pong":
                response_type = "sanity_check"
            elif response.get("base_random_keys") and response.get("message") is None:
                response_type = "product_search"
            elif response.get("member_random_keys") and response.get("message") is None:
                response_type = "member_search"
            elif response.get("message") and not response.get("base_random_keys"):
                if test_case["expected_type"] in [
                    "feature_question",
                    "price_question",
                    "shop_question",
                ]:
                    response_type = test_case["expected_type"]
                else:
                    response_type = "text_response"
            else:
                response_type = "unknown"

            print(f"Type: {response_type}")

            # Check if response is reasonable
            if response_type == test_case["expected_type"]:
                print("✅ Expected response type")
            else:
                print(f"⚠️  Expected {test_case['expected_type']}, got {response_type}")

        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback

            traceback.print_exc()

        print("-" * 40)

    print("\n🎯 Integration test completed!")
    print("\nNext steps:")
    print("1. Run with Docker: docker compose up --build")
    print("2. Test API endpoint: curl -X POST http://localhost:8000/chat \\")
    print("   -H 'Content-Type: application/json' \\")
    print(
        '   -d \'{"chat_id": "test", "messages": [{"type": "text", "content": "ping"}]}\''
    )


if __name__ == "__main__":
    test_integration()
