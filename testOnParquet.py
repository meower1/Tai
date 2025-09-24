import pandas as pd
import base64
import requests


def url_to_base64(url: str) -> str:
    """Download image from URL and return base64 encoded string"""
    response = requests.get(url)
    response.raise_for_status()
    return base64.b64encode(response.content).decode('utf-8')


# Load the parquet file
parquet_file = 'datasets/base_products_HASH.parquet'
df = pd.read_parquet(parquet_file)

# Function to get image URL by random_key
def get_image_url_by_random_key(random_key: str) -> str:
    row = df[df['random_key'] == random_key]
    if not row.empty:
        return row.iloc[0]['image_url']
    return None

# Function to get image bytes by random_key
def get_image_bytes_by_random_key(random_key: str) -> bytes:
    url = get_image_url_by_random_key(random_key)
    if url:
        response = requests.get(url)
        if response.status_code == 200:
            return response.content
    return None

# Test function
def test_get_image_by_random_key(random_key: str):
    url = get_image_url_by_random_key(random_key)
    print(f"Image URL for random_key {random_key}: {url}")

    image_bytes = get_image_bytes_by_random_key(random_key)
    if image_bytes:
        print(f"Image bytes length: {len(image_bytes)}")
    else:
        print("Failed to fetch image bytes")


if __name__ == '__main__':
    # test_url = 'https://image.torob.com/base/images/W8/5y/W85yZcZPUOKkOaK0.jpg'
    # b64_str = url_to_base64(test_url)
    # print(b64_str)

    test_random_key = 'wytpdo'  # Replace with actual random_key
    test_get_image_by_random_key(test_random_key)