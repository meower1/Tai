#!/usr/bin/env python3
"""
Upload base_products_HASH.parquet to Elasticsearch as 'based_products_image_hash' index.

This script reads the parquet file containing product data with image hashes
and uploads it to Elasticsearch with proper mapping for efficient querying.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd
from dotenv import load_dotenv
from elasticsearch import Elasticsearch, helpers
from elasticsearch.exceptions import ApiError, TransportError

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(f'upload_image_hash_{time.strftime("%Y%m%d_%H%M%S")}.log'),
    ],
)
logger = logging.getLogger(__name__)


def get_elasticsearch_client() -> Elasticsearch:
    """Create and return an Elasticsearch client using environment variables."""
    es_url = os.getenv("ELASTICSEARCH_URL")
    es_user = os.getenv("ELASTICSEARCH_USERNAME")
    es_password = os.getenv("ELASTICSEARCH_PASSWORD")

    if not es_url:
        raise ValueError("ELASTICSEARCH_URL not set in environment")

    logger.info(f"Connecting to Elasticsearch at: {es_url}")

    if es_user and es_password:
        client = Elasticsearch(
            hosts=[es_url],
            basic_auth=(es_user, es_password),
            verify_certs=True,
            request_timeout=30,
            retry_on_timeout=True,
            max_retries=3,
        )
        logger.info("Elasticsearch client initialized with authentication")
    else:
        client = Elasticsearch(
            hosts=[es_url],
            verify_certs=True,
            request_timeout=30,
        )
        logger.info("Elasticsearch client initialized without authentication")

    # Test connection with cluster info instead of ping
    try:
        info = client.info()
        logger.info(
            f"Successfully connected to Elasticsearch cluster: {info.get('cluster_name', 'unknown')}"
        )
        logger.info(
            f"Elasticsearch version: {info.get('version', {}).get('number', 'unknown')}"
        )
    except Exception as e:
        logger.error(f"Failed to connect to Elasticsearch: {e}")
        raise ConnectionError(f"Failed to connect to Elasticsearch: {e}")

    return client


def create_index_mapping(
    client: Elasticsearch, index_name: str, delete_existing: bool = False
) -> None:
    """Create the index with appropriate mapping for product data with image hashes."""

    if client.indices.exists(index=index_name):
        if delete_existing:
            logger.warning(f"Deleting existing index: {index_name}")
            client.indices.delete(index=index_name)
        else:
            logger.info(f"Index {index_name} already exists, skipping creation")
            return

    mapping = {
        "settings": {
            "number_of_shards": 1,
            "number_of_replicas": 1,
            "index.max_result_window": 10000,
        },
        "mappings": {
            "properties": {
                "random_key": {"type": "keyword"},
                "name_fa": {"type": "text", "analyzer": "standard"},
                "name_en": {"type": "text", "analyzer": "standard"},
                "category_id": {"type": "keyword"},
                "category_name": {"type": "text"},
                "brand_id": {"type": "keyword"},
                "brand_name": {"type": "text"},
                "image_url": {"type": "keyword", "index": False},
                "image_phash": {
                    "type": "keyword"
                },  # Perceptual hash for image similarity
                "extra_features": {
                    "type": "object",
                    "enabled": False,
                },  # Store as-is without indexing
                "created_at": {
                    "type": "date",
                    "format": "epoch_millis||strict_date_optional_time",
                },
            }
        },
    }

    logger.info(f"Creating index: {index_name}")
    client.indices.create(index=index_name, body=mapping)
    logger.info(f"Index {index_name} created successfully")


def prepare_document(row: pd.Series) -> Dict[str, Any]:
    """Convert a DataFrame row to an Elasticsearch document."""
    doc = {}

    # Handle each field with proper type conversion
    for key, value in row.items():
        # Skip NaN/None values
        if pd.isna(value):
            continue

        # Convert numpy types to Python native types
        if hasattr(value, "item"):
            value = value.item()

        # Handle specific field types
        if key == "extra_features":
            # Parse JSON string if it's a string, otherwise keep as-is
            if isinstance(value, str):
                try:
                    doc[key] = json.loads(value)
                except json.JSONDecodeError:
                    doc[key] = value
            else:
                doc[key] = value
        elif key == "created_at":
            # Ensure timestamp is properly formatted
            if isinstance(value, (int, float)):
                doc[key] = int(value)
            else:
                doc[key] = value
        else:
            doc[key] = value

    return doc


def generate_bulk_actions(df: pd.DataFrame, index_name: str, batch_size: int = 500):
    """Generate bulk indexing actions from DataFrame."""
    for start_idx in range(0, len(df), batch_size):
        batch = df.iloc[start_idx : start_idx + batch_size]

        actions = []
        for _, row in batch.iterrows():
            doc = prepare_document(row)

            # Use random_key as document ID for idempotent uploads
            action = {
                "_index": index_name,
                "_id": row.get("random_key", None),
                "_source": doc,
            }
            actions.append(action)

        yield actions


def upload_data(
    client: Elasticsearch,
    df: pd.DataFrame,
    index_name: str,
    batch_size: int = 500,
    start_from: int = 0,
) -> Dict[str, int]:
    """Upload DataFrame to Elasticsearch using bulk API."""

    logger.info(f"Starting upload of {len(df)} documents to {index_name}")
    logger.info(f"Batch size: {batch_size}, Starting from: {start_from}")

    if start_from > 0:
        df = df.iloc[start_from:]
        logger.info(f"Resuming from document {start_from}")

    success_count = 0
    error_count = 0
    total_docs = len(df)

    for batch_actions in generate_bulk_actions(df, index_name, batch_size):
        try:
            # Use helpers.bulk for efficient bulk indexing
            success, errors = helpers.bulk(
                client.options(request_timeout=60),
                batch_actions,
                stats_only=False,
                raise_on_error=False,
            )

            success_count += success

            if errors:
                error_count += len(errors)
                logger.warning(f"Batch had {len(errors)} errors")
                # Log first few errors for debugging
                for error in errors[:3]:
                    logger.error(f"Error: {error}")

            # Progress update
            progress = (success_count / total_docs) * 100
            logger.info(
                f"Progress: {success_count}/{total_docs} ({progress:.1f}%) | "
                f"Errors: {error_count}"
            )

        except (ApiError, TransportError) as e:
            logger.error(f"Elasticsearch error during batch upload: {e}")
            error_count += len(batch_actions)
        except Exception as e:
            logger.error(f"Unexpected error during batch upload: {e}")
            error_count += len(batch_actions)

    logger.info(f"Upload completed | Success: {success_count} | Errors: {error_count}")

    return {"success": success_count, "errors": error_count, "total": total_docs}


def verify_upload(client: Elasticsearch, index_name: str, expected_count: int) -> bool:
    """Verify that the upload was successful by checking document count."""
    try:
        # Refresh index to get accurate count
        client.indices.refresh(index=index_name)

        # Get document count
        count = client.count(index=index_name)["count"]
        logger.info(f"Index {index_name} contains {count} documents")

        if count == expected_count:
            logger.info("✓ Document count matches expected count")
            return True
        else:
            logger.warning(
                f"⚠ Document count mismatch: expected {expected_count}, got {count}"
            )
            return False

    except Exception as e:
        logger.error(f"Error verifying upload: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Upload base_products_HASH.parquet to Elasticsearch"
    )
    parser.add_argument(
        "--file",
        type=str,
        default="datasets/base_products_HASH.parquet",
        help="Path to the parquet file (default: datasets/base_products_HASH.parquet)",
    )
    parser.add_argument(
        "--index",
        type=str,
        default="based_products_image_hash",
        help="Elasticsearch index name (default: based_products_image_hash)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=500,
        help="Batch size for bulk uploads (default: 500)",
    )
    parser.add_argument(
        "--delete-existing",
        action="store_true",
        help="Delete existing index before uploading",
    )
    parser.add_argument(
        "--start-from",
        type=int,
        default=0,
        help="Start uploading from this document index (for resuming)",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Upload only a sample of N documents (for testing)",
    )

    args = parser.parse_args()

    # Validate file path
    file_path = Path(args.file)
    if not file_path.exists():
        logger.error(f"File not found: {file_path}")
        sys.exit(1)

    logger.info("=" * 80)
    logger.info("Elasticsearch Image Hash Products Upload")
    logger.info("=" * 80)
    logger.info(f"Source file: {file_path}")
    logger.info(f"Target index: {args.index}")
    logger.info("=" * 80)

    try:
        # Load parquet file
        logger.info("Loading parquet file...")
        df = pd.read_parquet(file_path)
        logger.info(f"Loaded {len(df)} rows from parquet file")
        logger.info(f"Columns: {list(df.columns)}")

        # Sample data if requested
        if args.sample:
            logger.info(f"Using sample of {args.sample} documents")
            df = df.head(args.sample)

        # Connect to Elasticsearch
        client = get_elasticsearch_client()

        # Create index with mapping
        create_index_mapping(client, args.index, args.delete_existing)

        # Upload data
        start_time = time.time()
        results = upload_data(client, df, args.index, args.batch_size, args.start_from)
        elapsed_time = time.time() - start_time

        logger.info("=" * 80)
        logger.info("Upload Summary")
        logger.info("=" * 80)
        logger.info(f"Total documents: {results['total']}")
        logger.info(f"Successfully uploaded: {results['success']}")
        logger.info(f"Errors: {results['errors']}")
        logger.info(f"Time elapsed: {elapsed_time:.2f} seconds")
        logger.info(f"Upload rate: {results['success'] / elapsed_time:.1f} docs/sec")
        logger.info("=" * 80)

        # Verify upload
        if results["errors"] == 0:
            verify_upload(client, args.index, results["success"])

        logger.info("✓ Upload process completed successfully")

    except KeyboardInterrupt:
        logger.warning("\n⚠ Upload interrupted by user")
        logger.info("You can resume by using --start-from option")
        sys.exit(1)
    except Exception as e:
        logger.error(f"✗ Upload failed with error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
