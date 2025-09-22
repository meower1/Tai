import argparse
from pathlib import Path

import pandas as pd


def search_products(parquet_path: Path, query: str) -> pd.DataFrame:
    """Load the parquet file and return rows whose Persian name contains the query."""
    df = pd.read_parquet(parquet_path, engine="pyarrow")
    # Use case-insensitive contains match to keep the search flexible.
    mask = df["persian_name"].fillna("").str.contains(query, case=False, regex=False)
    return df[mask]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Find products in base_products.parquet."
    )
    parser.add_argument(
        "--query",
        default="SRF8700",
        help="Product name (or part of it) to search for in the persian_name column.",
    )
    parser.add_argument(
        "--file",
        default="data/base_products.parquet",
        help="Path to the parquet file with product data.",
    )
    args = parser.parse_args()

    parquet_path = Path(args.file)
    if not parquet_path.is_file():
        raise SystemExit(f"Parquet file not found: {parquet_path}")

    matches = search_products(parquet_path, args.query)
    if matches.empty:
        print("No products matched the query.")
    else:
        print(matches)


if __name__ == "__main__":
    main()
