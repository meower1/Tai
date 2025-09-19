from typing import Optional
import pandas as pd
from langchain import LLMChain, PromptTemplate
from langchain.chat_models import ChatOpenAI

def product_agent(record: dict, query: str, openai_api_key: str, openai_base_url: Optional[str] = None, llm=None, members_df: Optional[pd.DataFrame] = None, shops_df: Optional[pd.DataFrame] = None, cities_df: Optional[pd.DataFrame] = None, model: str = "gpt-4.1-mini", temperature: float = 0) -> str:
    if llm is None:
        llm = ChatOpenAI(
            api_key=openai_api_key,
            model=model,
            temperature=temperature,
            base_url=openai_base_url,
        )

    # Prepare extra_features string
    extra_features = record.get("extra_features", "{}")
    # extra_features might be a JSON string, parse if needed
    if isinstance(extra_features, str):
        import json
        try:
            extra_features_dict = json.loads(extra_features)
        except Exception:
            extra_features_dict = {}
    else:
        extra_features_dict = extra_features

    extra_features_str = "\n".join(
        f"- {key}: {value}" for key, value in extra_features_dict.items() if value
    )

    # Prepare members string from members_df using keys in record['members']
    members_keys = record.get("members", [])
    members_str_lines = []
    if members_df is not None and len(members_keys) > 0 and shops_df is not None and cities_df is not None:
        for key in members_keys:
            member_row = members_df[members_df["random_key"] == key]
            if not member_row.empty:
                shop_id = member_row.iloc[0].get("shop_id", "Unknown")
                price = member_row.iloc[0].get("price", "N/A")
                # Fetch has_warranty and city_id from shops_df
                shop_row = shops_df[shops_df["id"] == shop_id]
                has_warranty = False
                city_name = "Unknown"
                if not shop_row.empty:
                    has_warranty = shop_row.iloc[0].get("has_warranty", False)
                    city_id = shop_row.iloc[0].get("city_id", None)
                    if city_id is not None:
                        city_row = cities_df[cities_df["id"] == city_id]
                        if not city_row.empty:
                            city_name = city_row.iloc[0].get("name", "Unknown")

                members_str_lines.append(f"- {shop_id}: {price} Toman, Warranty: {has_warranty}, City: {city_name}")

    members_str = "\n".join(members_str_lines)
    print(members_str)
    # Add unique shop count to prompt context
    unique_shop_count = len(set([line.split(":")[0].strip() for line in members_str_lines]))

    # Prepare prompt template
    template = f"""
You are a product assistant. 
You will be given a product record with two types of information:

1. Extra Features → product specifications (e.g., color, size, material, etc.)
2. Sellers → list of seller stores and the prices they offer.

---
Product:
- Name: {{persian_name}}
- Extra Features:
{{extra_features}}
- Sellers:
{{members}}

Number of unique seller stores: {unique_shop_count}

---
User Question: {{query}}

---
Instructions:
- If the question is about product features (like size, color, material, etc.), answer ONLY based on Extra Features, in natural language.
- If the question is about price or sellers (like "how much is it?" or "where to buy?"), answer ONLY with the numeric price (int or float). 
  Do not include currency symbols, text, or units. Just output the number.
- If the question is about how many stores have this product, answer based on the count of seller stores in members.
- If multiple prices exist, return the lowest price as a number.
- If the information is missing, reply: "This information is not available."
- Answers must be short and concise.
"""

    prompt = PromptTemplate(
        input_variables=["persian_name", "extra_features", "members", "query"],
        template=template,
    )

    chain = LLMChain(llm=llm, prompt=prompt)

    result = chain.run(
        persian_name=record.get("persian_name", ""),
        extra_features=extra_features_str,
        members=members_str,
        query=query,
    )

    return result.strip()


# Example usage:



if __name__ == '__main__':
    import pandas as pd

    # Load members dataset
    members_df = pd.read_parquet("poj/datasets/members.parquet")
    shops_df = pd.read_parquet("poj/datasets/shops.parquet")
    cities_df = pd.read_parquet("poj/datasets/cities.parquet")

    # Example product record
    record = {'image_url': 'https://image.torob.com/base/images/lc/pU/lcpU9_nSOlINWTwq.jpg', 'random_key': 'matdva', 'category_id': 1305, 'brand_id': 73, 'english_name': '', 'persian_name': 'چای ساز بوش مدل PB-78TS ظرفیت ۲.۵ لیتر با کتری پیرکس', 'extra_features': '{"power": "1800 w", "originality": "", "stock_status": "new", "kettle_capacity": "2.5 liter", "material_kettle": "\\u067e\\u06cc\\u0631\\u06a9\\u0633", "teapot_capacity": "1 liter"}', 'members': ['foptkj', 'thexzk', 'epwkcq', 'twamel', 'nqtlwe', 'zwhkqj',
       'sycwmv', 'rufvwt', 'oeehiv', 'dmvmqk', 'vfeich', 'rnzasr',
       'ekzzsn', 'wunjad', 'edtwtb', 'bsgmqm', 'mceqkr', 'idybed',
       'syrfwk']}
    feature_query = "قیمت متوسط چای ساز بوش مدل PB-78TS ظرفیت ۲.۵ لیتر با کتری پیرکس در شهر قم چقدر است؟"

    # Run product_agent

    openai_api_key="trb-5e5dbed606284c68df-d9cc-401b-8fb5-dabe83edbcf8"
    openai_base_url="https://turbo.torob.com/v1"

    answer1 = product_agent(record, feature_query, openai_api_key=openai_api_key, openai_base_url=openai_base_url, members_df=members_df, shops_df=shops_df, cities_df=cities_df)
    #answer2 = product_agent(record, price_query, openai_api_key=openai_api_key, openai_base_url=openai_base_url, members_df=members_df)

    print(f"Feature Query Answer: {answer1}")
    #print(f"Price Query Answer: {answer2}")

    # Basic assertions
    assert isinstance(answer1, str)
    #assert isinstance(answer2, str)

    print("Test passed.")