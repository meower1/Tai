#!/usr/bin/env python3
"""
Test script to verify the updated search logic with model code extraction.
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.services.product_search import extract_model_codes, extract_ai_enhanced_codes

def test_model_code_extraction():
    """Test the updated model code extraction functionality."""
    print("🧪 Testing Updated Model Code Extraction")
    print("=" * 50)
    
    test_cases = [
        "من دنبال خرید تابلو نقاشی هدیه هنری مدل G0231 هستم.",
        "من دنبال خرید تابلو نقاشی هدیه هنری مدل G0232 هستم.",
        "من دنبال خرید تابلو نقاشی هدیه هنری مدل G0230 هستم.",
        "ساعت دیواری A56 مشکی",
        "گوشی موبایل شیائومی A99 جدید",
        "لطفاً دراور چهار کشو کد D14 را برای من تهیه کنید",
        "میز چوبی ساده بدون کد"
    ]
    
    for i, test_input in enumerate(test_cases, 1):
        print(f"\n{i}. Input: {test_input}")
        
        # Test model code extraction
        model_codes = extract_model_codes(test_input)
        print(f"   Model Codes: {model_codes}")
        
        # Test AI enhanced code extraction
        ai_codes = extract_ai_enhanced_codes(test_input)
        if ai_codes:
            print(f"   AI Codes: {[f\"{code['code']}(priority:{code['priority']})\" for code in ai_codes]}")
        else:
            print(f"   AI Codes: None")
    
    print("\n✅ Model code extraction test completed!")

if __name__ == "__main__":
    test_model_code_extraction()