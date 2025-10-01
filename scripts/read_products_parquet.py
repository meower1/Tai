"""Fetch a small sample of products directly from Elasticsearch."""
import os
from pathlib import Path
from typing import Any, Dict

from elasticsearch import Elasticsearch
from elasticsearch.exceptions import ApiError, TransportError

SAMPLE_SIZE = 5
ENV_FILE = Path(__file__).resolve().parent / ".env"
NON_EMPTY_ENGLISH_NAME_QUERY = {
    "bool": {
        "filter": [{"exists": {"field": "english_name"}}],
        "must_not": [
            {"term": {"english_name.keyword": ""}},
            {"term": {"english_name": ""}},
        ],
    }
}
NON_EMPTY_PERSIAN_NAME_QUERY = {
    "bool": {
        "filter": [{"exists": {"field": "persian_name"}}],
        "must_not": [
            {"term": {"persian_name.keyword": ""}},
            {"term": {"persian_name": ""}},
        ],
    }
}


def load_env() -> None:
    if not ENV_FILE.exists():
        return

    for line in ENV_FILE.read_text().splitlines():
        if not line or line.strip().startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def read_env(var_name: str) -> str:
    value = os.getenv(var_name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {var_name}")
    return value


def fetch_sample(client: Elasticsearch, index: str, size: int) -> list[Dict[str, Any]]:
    response = client.search(index=index, query=NON_EMPTY_ENGLISH_NAME_QUERY, size=size)
    return response.get("hits", {}).get("hits", [])


def count_matching(client: Elasticsearch, index: str, query: Dict[str, Any]) -> int:
    response = client.count(index=index, query=query)
    return response.get("count", 0)


def scrub_embeddings(source: Dict[str, Any]) -> Dict[str, Any]:
    filtered: Dict[str, Any] = {}
    for key, value in source.items():
        key_lower = key.lower()
        if "embed" in key_lower or key_lower.endswith("_vector"):
            continue
        filtered[key] = value
    return filtered


def main() -> None:
    load_env()

    url = read_env("ELASTICSEARCH_URL")
    username = read_env("ELASTICSEARCH_USERNAME")
    password = read_env("ELASTICSEARCH_PASSWORD")
    index = read_env("ELASTICSEARCH_INDEX")

    client = Elasticsearch(url, basic_auth=(username, password))

    try:
        total_docs = client.count(index=index, query={"match_all": {}}).get("count", 0)
        english_name_count = count_matching(client, index, NON_EMPTY_ENGLISH_NAME_QUERY)
        persian_name_count = count_matching(client, index, NON_EMPTY_PERSIAN_NAME_QUERY)
        hits = fetch_sample(client, index, SAMPLE_SIZE)
    except (ApiError, TransportError) as exc:
        raise SystemExit(f"Failed to query Elasticsearch: {exc}") from exc

    if not hits:
        print("No documents returned.")
        print(f"Total documents: {total_docs}")
        print(f"Documents with english_name: {english_name_count}")
        print(f"Documents with persian_name: {persian_name_count}")
        return

    for idx, hit in enumerate(hits, start=1):
        source = scrub_embeddings(hit.get("_source", {}))
        print(f"Document {idx}:\n{_pretty_dict(source)}\n")

    print(f"Documents fetched: {len(hits)}")
    print(f"Total documents: {total_docs}")
    print(f"Documents with english_name: {english_name_count}")
    print(f"Documents with persian_name: {persian_name_count}")


def _pretty_dict(data: Dict[str, Any]) -> str:
    return "\n".join(f"  {key}: {value}" for key, value in data.items())


if __name__ == "__main__":
    main()
