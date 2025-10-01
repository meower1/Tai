#!/usr/bin/env python3
"""
Test script to verify UnifiedImageSearchPipeline works with Elasticsearch
"""

import os
import sys
import asyncio
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add parent directory to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from app.services.image_Product_Finder import UnifiedImageSearchPipeline


async def test_pipeline_initialization():
    """Test that the pipeline can initialize and load data from Elasticsearch"""
    
    print("=" * 80)
    print("Testing UnifiedImageSearchPipeline with Elasticsearch")
    print("=" * 80)
    
    try:
        # Initialize pipeline
        print("\n1. Initializing pipeline...")
        pipeline = UnifiedImageSearchPipeline(
            es_index=os.getenv("ELASTICSEARCH_IMAGE_HASH_INDEX", "based_products_image_hash"),
            api_key=os.getenv("GITHUB_TOKEN"),
            base_url=os.getenv("GITHUB_MODELS_BASE_URL"),
            temperature=0.1,
            n_candidates=100,
            top_k_layer2=10
        )
        
        print(f"✓ Pipeline initialized successfully")
        print(f"  - Dataset size: {len(pipeline.dataset_keys):,} products")
        print(f"  - Hashes loaded: {pipeline.dataset_hashes.shape[0]:,}")
        print(f"  - URLs loaded: {len(pipeline.dataset_urls):,}")
        
        # Verify data structure
        print("\n2. Verifying data structure...")
        if pipeline.dataset_keys and pipeline.dataset_hashes is not None:
            print(f"✓ Data structure valid")
            print(f"  - Sample random_key: {pipeline.dataset_keys[0]}")
            print(f"  - Sample URL: {pipeline.dataset_urls[0]}")
            print(f"  - Hash array shape: {pipeline.dataset_hashes.shape}")
        else:
            print("✗ Data structure invalid")
            return False
        
        # Test hash conversion
        print("\n3. Testing hash conversion...")
        sample_hash = "a1b2c3d4e5f6g7h8"
        try:
            bits = pipeline._phash_to_bits(sample_hash)
            print(f"✓ Hash conversion working")
            print(f"  - Input hash: {sample_hash}")
            print(f"  - Output bits shape: {bits.shape}")
        except Exception as e:
            print(f"✗ Hash conversion failed: {e}")
            return False
        
        print("\n" + "=" * 80)
        print("✓ All tests passed!")
        print("=" * 80)
        
        return True
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main test function"""
    success = asyncio.run(test_pipeline_initialization())
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
