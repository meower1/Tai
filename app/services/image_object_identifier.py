import base64
import requests
from langchain.chat_models import ChatOpenAI
def get_base64_encoded_image(image_url: str):
    response = requests.get(image_url)
    response.raise_for_status()
    image_data = response.content
    base64_image = base64.b64encode(image_data).decode("utf-8")
    return base64_image

# تعریف مدل با پروکسی و کلید
llm = ChatOpenAI(
    model="gpt-4.1-mini",
    api_key="trb-5e5dbed606284c68df-d9cc-401b-8fb5-dabe83edbcf8",
    base_url="https://turbo.torob.com/v1",  # آدرس پروکسی
    temperature=0
)

def detect_main_object(base64_image: str):
    message = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "فقط اسم آبجکت یا مفهوم اصلی تصویر را بده. توضیح اضافه ممنوع."},
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/jpeg;base64,{base64_image}"
                    }
                }
            ]
        }
    ]
    response = llm.invoke(message)
    return response.content


if __name__ == "__main__":
    img_url = "https://image.torob.com/base/images/ea/f5/eaf50--a1Uz0H0Ei.jpg"
    b64 = get_base64_encoded_image(img_url)
    result = detect_main_object(b64)
    print({
        "message": result,
        "base_random_keys": None,
        "member_random_keys": None
    })
