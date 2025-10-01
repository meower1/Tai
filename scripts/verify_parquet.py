#!/usr/bin/env python3
"""Quick verification script to check the parquet file structure."""

import pandas as pd
from pathlib import Path

file_path = Path("datasets/base_products_HASH.parquet")

if not file_path.exists():
    print(f"❌ File not found: {file_path}")
    exit(1)

print("=" * 80)
print(f"Parquet File Analysis: {file_path}")
print("=" * 80)

# Load the parquet file
df = pd.read_parquet(file_path)

print(f"\n📊 Total rows: {len(df):,}")
print(f"📋 Total columns: {len(df.columns)}")

print("\n🔍 Columns:")
for i, col in enumerate(df.columns, 1):
    print(f"  {i}. {col} ({df[col].dtype})")

print("\n📈 Data Summary:")
print(df.info())

print("\n🔎 First 3 rows:")
print(df.head(3))

print("\n✅ Null value counts:")
print(df.isnull().sum())

if "image_phash" in df.columns:
    print(f"\n🖼️  Image hash statistics:")
    print(f"  - Total hashes: {df['image_phash'].notna().sum():,}")
    print(f"  - Missing hashes: {df['image_phash'].isna().sum():,}")
    print(
        f"  - Sample hash: {df['image_phash'].dropna().iloc[0] if len(df['image_phash'].dropna()) > 0 else 'N/A'}"
    )

if "random_key" in df.columns:
    print(f"\n🔑 Random key statistics:")
    print(f"  - Total keys: {df['random_key'].notna().sum():,}")
    print(f"  - Unique keys: {df['random_key'].nunique():,}")
    print(f"  - Sample key: {df['random_key'].iloc[0] if len(df) > 0 else 'N/A'}")

print("\n" + "=" * 80)
print("✓ Verification complete")
