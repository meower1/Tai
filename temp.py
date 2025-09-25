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
        "https://image.torob.com/base/images/K1/aU/K1aUuBe-4GQdmW3Z.jpg"
    )
)


# import base64

# # This is the Base64 string you got earlier
# base64_string = get_base64_encoded_image(
#     "https://image.torob.com/base/images/K1/aU/K1aUuBe-4GQdmW3Z.jpg"
# )

# # Decode it back into raw image bytes
# image_data = base64.b64decode(base64_string)

# # Write the bytes into a file (e.g., JPEG)
# with open("output.jpg", "wb") as f:
#     f.write(image_data)

# print("Image saved as output.jpg")
