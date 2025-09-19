"""
Debug script for the failing flower bag test
"""

import os
import logging
from app.services.chat_logic import build_chat_response

# Enable debug logging
logging.basicConfig(
    level=logging.DEBUG, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)


# Test the specific failing case
def test_flower_bag_debug():
    print("=" * 60)
    print("DEBUG: Testing flower bag product")
    print("=" * 60)

    request_text = "درخواست محصول فلاور بگ شامل رز سفید، آفتابگردان، عروس و ورونیکا."
    print(f"Input query: {request_text}")

    messages = [{"type": "text", "content": request_text}]
    result = build_chat_response("test_chat", messages)

    print(f"\nResult:")
    print(f"  message: {result.get('message')}")
    print(f"  base_random_keys: {result.get('base_random_keys')}")
    print(f"  member_random_keys: {result.get('member_random_keys')}")

    expected = "qamhdc"
    actual = (
        result.get("base_random_keys", [None])[0]
        if result.get("base_random_keys")
        else None
    )

    print(f"\nExpected: {expected}")
    print(f"Actual: {actual}")
    print(f"Match: {expected == actual}")

    if expected != actual:
        print("\n❌ TEST FAILED!")
        print("This query should return the same result as before our changes.")
        print("The issue might be in our model detection logic.")
    else:
        print("\n✅ TEST PASSED!")


if __name__ == "__main__":
    test_flower_bag_debug()
