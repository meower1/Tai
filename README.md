# Tai Shopping Assistant Template

FastAPI starter project for building the Tai AI shopping assistant required by the Torob hackathon. The current implementation focuses on the mandatory `/chat` endpoint, sanity-check scenario ("سناریو صفر"), and supporting infrastructure.

## Features

- Functional FastAPI structure with modular service/helper layers
- `/chat` endpoint backed by Pydantic models for request validation
- Health check endpoint at `/health`
- Dockerfile and Docker Compose setup for containerized runs
- Cloud Elasticsearch integration with two main indices:
  - `products_embeddings`: Base products with vector embeddings for similarity search
  - `members`: Shop-specific product variants (1.95M records from 23,235 shops)

## Getting Started

### Local development

1. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Run the API with Uvicorn:
   ```bash
   uvicorn app.main:app --reload
   ```
3. Interact with the API at `http://127.0.0.1:8000`

### Docker

Build and run the containerized service using either single Docker or Docker Compose.

**Docker:**

```bash
docker build -t tai-assistant .
docker run --rm -p 8000:8000 tai-assistant
```

**Docker Compose:**

```bash
docker compose up --build
```

## Example Requests

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"chat_id": "sanity-check-ping", "messages": [{"type": "text", "content": "ping"}]}'
```

## Next Steps

- Implement advanced natural-language understanding to cover subsequent contest scenarios
- Integrate retrieval/ranking logic backed by the provided product datasets
- Add observability, persistence, and deployment automation as needed
