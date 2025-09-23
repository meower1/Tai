import base64
import requests


def get_base64_encoded_image(image_url: str):
    response = requests.get(image_url)
    response.raise_for_status()
    image_data = response.content
    base64_image = base64.b64encode(image_data).decode("utf-8")
    assert base64.b64decode(base64_image) == image_data
    return base64_image


print(
    get_base64_encoded_image(
        "https://image.torob.com/base/images/7i/p6/7ip6Yt4qrJWb_ra8.jpg"
    )
)
