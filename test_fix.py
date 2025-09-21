#!/usr/bin/env python3

import json
from typing import Any, Dict, List

def _build_refinement_prompt(cleaned_query: str, products: List[Dict[str, Any]]) -> str:
    products_json = json.dumps(products, ensure_ascii=False)
    return f"""
You are a Persian product matching expert. Your task is to find the best matching product based on ALL identifying information in the query, with special focus on product codes/models.

Query: "{cleaned_query}"
Products: {products_json}

Matching Strategy:
1. First Priority - Exact Code/Model Match:
   - Look for EXACT matches of product codes (e.g., "مدل 122", "کد GE9845", "A52")
   - Product codes can appear in various formats:
     * "مدل XXX" or "model XXX"
     * "کد XXX" or "code XXX"
     * Standalone alphanumeric codes
   - The code in the product title might be formatted differently (with/without spaces, dashes, etc.)

2. Second Priority - Complete Product Name Match:
   - If no code exists, match based on the complete product description
   - Consider all key attributes: brand, type, material, size, color, features

3. Scoring Rules:
   - EXACT code match = highest priority (even if other attributes differ slightly)
   - When multiple products have the same code, prefer the one with more matching attributes
   - For products without codes, use similarity of full product name

Important Persian-specific Considerations:
- "مدل" means "model"
- "کد" means "code"
- Numbers can be in Persian (۰۱۲۳۴۵۶۷۸۹) or English (0123456789)
- Codes might have different formatting (122 vs ۱۲۲, GE9845 vs GE-9845)

Return Format:
{{
  "top_product_id": "product_id_of_best_match",
  "products": [
    {{
      "product_id": "best_match_id",
      "product_title": "best_match_title"
    }},
    {{
      "product_id": "second_best_id",
      "product_title": "second_best_title"
    }},
    {{
      "product_id": "third_best_id",
      "product_title": "third_best_title"
    }}
  ]
}}

Examples:

Query: "ساعت دیواری مدرن فلزی سایز 60 مدل 122"
Products: [
  {{"product_id": "vbptlg", "product_title": "ساعت دیواری مدرن فلزی مدل 122 سایز 60"}},
  {{"product_id": "ceohgl", "product_title": "ساعت دیواری مدرن فلزی سایز 60"}}
]
Return:
{{
  "top_product_id": "vbptlg",
  "products": [
    {{"product_id": "vbptlg", "product_title": "ساعت دیواری مدرن فلزی مدل 122 سایز 60"}},
    {{"product_id": "ceohgl", "product_title": "ساعت دیواری مدرن فلزی سایز 60"}}
  ]
}}

Query: "آبمیوه گیری جنرال مدل GE9845"
Products: [
  {{"product_id": "abc123", "product_title": "آبمیوه گیری جنرال GE9845 چند کاره"}},
  {{"product_id": "def456", "product_title": "آبمیوه گیری جنرال مدل GE9840"}}
]
Return:
{{
  "top_product_id": "abc123",
  "products": [
    {{"product_id": "abc123", "product_title": "آبمیوه گیری جنرال GE9845 چند کاره"}},
    {{"product_id": "def456", "product_title": "آبمیوه گیری جنرال مدل GE9840"}}
  ]
}}

Now process the given query and products:"""

# Test with the failing data
cleaned_query = 'آبمیوه گیری جنرال مدل GE9845 چند کاره'
products = [
    {'product_id': 'yspxyb', 'product_title': 'آبمیوه گیر جنرال مدل GE9845 ۱۵ کاره'}, 
    {'product_id': 'jayqvq', 'product_title': 'آبمیوه گیری چهار کاره از برلین مدل BE-1325 چند کاره'}, 
    {'product_id': 'knzuad', 'product_title': 'آبمیوه گیری چهار کاره مباشی مدل ME-JB2014'}
]

try:
    prompt = _build_refinement_prompt(cleaned_query, products)
    print("✓ String formatting works correctly!")
    print("First 200 characters of prompt:")
    print(prompt[:200] + "...")
except Exception as e:
    print(f"✗ Error: {e}")