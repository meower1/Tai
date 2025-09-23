import base64
import requests
from langchain.chat_models import ChatOpenAI

class ImageObjectIdentifier:
    def __init__(self, api_key: str, base_url: str, model: str = "gpt-4.1-mini", temperature: float = 0):
        self.llm = ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=temperature
        )

    def get_base64_encoded_image(self, image_url: str) -> str:
        response = requests.get(image_url)
        response.raise_for_status()
        image_data = response.content
        base64_image = base64.b64encode(image_data).decode("utf-8")
        return base64_image

    def detect_main_object(self, image_url: str, user_description: str) -> str:
        base64_image = self.get_base64_encoded_image(image_url)

        message = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"شرح ویژگی‌ها: {user_description}. فقط اسم آبجکت یا مفهوم اصلی تصویر را بده. توضیح اضافه ممنوع."},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{base64_image}"
                        }
                    }
                ]
            }
        ]
        response = self.llm.invoke(message)
        return response.content


if __name__ == "__main__":
    identifier = ImageObjectIdentifier(
        api_key="trb-5e5dbed606284c68df-d9cc-401b-8fb5-dabe83edbcf8",
        base_url="https://turbo.torob.com/v1"
    )
    img_url = "https://image.torob.com/base/images/J1/gk/J1gkKy-14kNYLuPk.jpg"
    user_desc = """  
شی اصلی توی تصویر چیه  
 """
    result = identifier.detect_main_object(img_url, user_desc)
    print({
        "message": result,
        "base_random_keys": None,
        "member_random_keys": None
    })
