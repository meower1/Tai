from typing import Optional
import pandas as pd
from langchain import LLMChain, PromptTemplate
from langchain.chat_models import ChatOpenAI


def product_agent(
    record: dict,
    query: str,
    openai_api_key: str,
    openai_base_url: Optional[str] = None,
    llm=None,
    members_df: Optional[pd.DataFrame] = None,
    model: str = "gpt-4.1-mini",
    temperature: float = 0.1,
) -> str:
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
    if members_df is not None and len(members_keys) > 0:
        for key in members_keys:
            member_row = members_df[members_df["random_key"] == key]
            if not member_row.empty:
                shop_id = member_row.iloc[0].get("shop_id", "Unknown")
                price = member_row.iloc[0].get("price", "N/A")
                members_str_lines.append(f"- {shop_id}: {price} Toman")

    members_str = "\n".join(members_str_lines)

    # Prepare prompt template
    template = """
You are a product assistant. 
You will be given a product record with two types of information:

1. Extra Features → product specifications (e.g., color, size, material, etc.)
2. Sellers → list of sellers and the prices they offer.

---
Product:
- Name: {persian_name}
- Extra Features:
{extra_features}
- Sellers:
{members}

---
User Question: {query}

---
Instructions:
- If the question is about product features (like size, color, material, etc.), answer ONLY based on Extra Features, in natural language.
- If the question is about price or sellers (like "how much is it?" or "where to buy?"), answer ONLY with the numeric price (int or float). 
  Do not include currency symbols, text, or units. Just output the number.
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


if __name__ == "__main__":
    import pandas as pd

    # Load members dataset
    members_df = pd.read_parquet("data/members.parquet")

    # Example product record
    record = {
        "image_url": "https://image.torob.com/base/images/YM/2H/YM2H1f9-I1hAHgqk.jpg",
        "random_key": "tlwrol",
        "category_id": 1547,
        "brand_id": -1,
        "english_name": "",
        "persian_name": "میز جلو مبلی اسمردیس مدل J131",
        "extra_features": '{"material": "\\u0645\\u0644\\u0627\\u0645\\u06cc\\u0646\\u0647", "originality": "", "stock_status": "new", "number_of_pieces": ""}',
        "members": ["ppickf"],
    }
    # Queries
    feature_query = (
        "کمترین قیمت برای دستگاه بخور سرد شیائومی مدل F628S ظرفیت ۵ لیتر چقدر است؟"
    )
    # price_query = "اقا قیمتش چنده"

    # Run product_agent

    openai_api_key = "trb-5e5dbed606284c68df-d9cc-401b-8fb5-dabe83edbcf8"
    openai_base_url = "https://turbo.torob.com/v1"

    answer1 = product_agent(
        record,
        feature_query,
        openai_api_key=openai_api_key,
        openai_base_url=openai_base_url,
        members_df=members_df,
    )
    # answer2 = product_agent(
    #     record,
    #     price_query,
    #     openai_api_key=openai_api_key,
    #     openai_base_url=openai_base_url,
    #     members_df=members_df,
    # )

    print(f"Feature Query Answer: {answer1}")
    # print(f"Price Query Answer: {answer2}")

    # Basic assertions
    assert isinstance(answer1, str)
    # assert isinstance(answer2, str)

    print("Test passed.")
