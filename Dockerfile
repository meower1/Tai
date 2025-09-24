FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
# COPY data ./data

# Copy the hash file into the container
COPY datasets/base_products_HASH.parquet /app/datasets/base_products_HASH.parquet

# If your app expects the file at a specific path, ensure that path is used in your code or set environment variable
ENV DATASET_FILE_PATH=/app/datasets/base_products_HASH.parquet

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
