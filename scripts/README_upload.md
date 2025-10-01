# Upload Image Hash Products to Elasticsearch

## Overview

This script uploads the `datasets/base_products_HASH.parquet` file to your Elasticsearch instance as the index `based_products_image_hash`.

## Prerequisites

1. **Python environment**: Activate your virtual environment

   ```bash
   source venv/bin/activate
   ```

2. **Required packages** (already installed):

   - pandas
   - fastparquet
   - elasticsearch (v8.x)
   - python-dotenv

3. **Environment variables**: Make sure `.env` file has:
   - `ELASTICSEARCH_URL`
   - `ELASTICSEARCH_USERNAME`
   - `ELASTICSEARCH_PASSWORD`

## Usage

### Basic Upload (Full Dataset)

Upload all 1,022,298 products:

```bash
python3 scripts/upload_image_hash_products.py
```

### Test with Sample Data

Test with 100 documents first:

```bash
python3 scripts/upload_image_hash_products.py --sample 100
```

### Custom Options

```bash
python3 scripts/upload_image_hash_products.py \
  --file datasets/base_products_HASH.parquet \
  --index based_products_image_hash \
  --batch-size 1000 \
  --delete-existing
```

### Resume Interrupted Upload

If the upload is interrupted, resume from where it left off:

```bash
python3 scripts/upload_image_hash_products.py --start-from 50000
```

## Command Line Arguments

- `--file`: Path to parquet file (default: `datasets/base_products_HASH.parquet`)
- `--index`: Elasticsearch index name (default: `based_products_image_hash`)
- `--batch-size`: Number of documents per batch (default: 500)
- `--delete-existing`: Delete existing index before uploading
- `--start-from`: Resume from specific document index
- `--sample`: Upload only N documents for testing

## Dataset Schema

The parquet file contains:

- `random_key`: Unique product identifier (used as Elasticsearch document ID)
- `image_url`: URL to product image
- `image_phash`: Perceptual hash for image similarity matching

## Index Mapping

The script creates an index with the following mapping:

```json
{
  "random_key": "keyword",
  "image_url": "keyword (not indexed)",
  "image_phash": "keyword"
}
```

## Performance

- Expected upload rate: ~40-100 docs/sec (varies by network)
- Full upload time: ~2-4 hours for 1M+ documents
- Batch size of 500 is optimized for reliability

## Monitoring

Logs are saved to: `upload_image_hash_YYYYMMDD_HHMMSS.log`

Real-time progress is shown in console:

```
Progress: 50000/1022298 (4.9%) | Errors: 0
```

## Verification

After upload completes, the script automatically:

1. Refreshes the index
2. Counts documents
3. Verifies count matches expected total

## Troubleshooting

### Connection Issues

If you see `Failed to connect to Elasticsearch`, verify:

- Elasticsearch URL is correct and accessible
- Credentials in `.env` are valid
- SSL certificates are valid

### Memory Issues

If running out of memory, reduce batch size:

```bash
python3 scripts/upload_image_hash_products.py --batch-size 100
```

### Resume After Interruption

Use `--start-from` to skip already uploaded documents:

```bash
# If interrupted at 100,000 documents
python3 scripts/upload_image_hash_products.py --start-from 100000
```

## Example: Full Production Upload

```bash
# 1. Activate virtual environment
source venv/bin/activate

# 2. Test with sample first
python3 scripts/upload_image_hash_products.py --sample 1000

# 3. If test succeeds, run full upload
python3 scripts/upload_image_hash_products.py

# 4. Monitor the logs
tail -f upload_image_hash_*.log
```

## Post-Upload

After successful upload, you can query the index:

```python
from elasticsearch import Elasticsearch
import os

client = Elasticsearch(
    hosts=[os.getenv("ELASTICSEARCH_URL")],
    basic_auth=(os.getenv("ELASTICSEARCH_USERNAME"),
                os.getenv("ELASTICSEARCH_PASSWORD"))
)

# Search by random_key
result = client.get(index="based_products_image_hash", id="your_random_key")

# Search by image hash
results = client.search(
    index="based_products_image_hash",
    body={
        "query": {
            "term": {"image_phash": "your_phash_value"}
        }
    }
)
```
