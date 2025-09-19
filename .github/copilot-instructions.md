# Tai Shopping Assistant - AI Agent Instructions

## Project Overview

Tai is a FastAPI-based conversational shopping assistant for the Torob hackathon. The architecture splits between API services (`app/`) and data processing pipelines (`data/`) with a functional programming approach and strict Pydantic validation.

## Contest Context & Scoring

- **9 evaluation scenarios** with varying difficulty (50-300 points each)
- **Public/Private leaderboards**: Different test sets for development vs final evaluation
- **Deployment requirement**: Must provide working domain with `/chat` endpoint
- **Multi-turn conversations**: Some scenarios allow up to 5 exchanges to reach solution

## Architecture Patterns

### Functional Service Layer

- **Core pattern**: Pure functions in `app/services/` handle business logic, side effects stay in API layer
- **Response format**: All `/chat` responses must include `message`, `base_random_keys`, `member_random_keys` fields (max 10 items each)
- **Validation**: All external inputs validated via Pydantic schemas in `app/schemas.py`
- **Example**: `build_chat_response()` in `chat_logic.py` demonstrates the extract→parse→respond pattern

### Cloud-Based Data Architecture

- **Data storage**: All product data is stored in cloud Elasticsearch instance
- **No local processing**: Parquet files are legacy - current implementation uses direct Elasticsearch queries
- **Vector search**: Product embeddings pre-loaded in Elasticsearch for similarity search
- **Real-time queries**: FastAPI app queries Elasticsearch directly for chat responses
- **Elasticsearch indices**:
  - `products_embeddings`: Base products with embeddings (1536-dim vectors) for similarity search
  - `members`: Shop-specific product variants (1.95M records) for pricing and availability queries

### Contest Scenarios (Progressive Activation)

```python
# Scenario 0 (50 pts): Sanity checks - IMPLEMENTED
"ping" → {"message": "pong", "base_random_keys": null, "member_random_keys": null}
"return base random key: X" → {"message": null, "base_random_keys": ["X"], "member_random_keys": null}
"return member random key: Y" → {"message": null, "base_random_keys": null, "member_random_keys": ["Y"]}

# Scenario 1 (150 pts): Direct product mapping
# Input: "لطفاً دراور چهار کشو (کد D14) را برای من تهیه کنید."
# Output: {"message": null, "base_random_keys": ["bmubxu"], "member_random_keys": null}

# Scenario 2 (150 pts): Product feature extraction
# Input: "عرض پارچه تریکو جودون 1/30 لاکرا گردباف نوریس به رنگ زرد طلایی چقدر است؟"
# Output: {"message": "1.18 meter", "base_random_keys": null, "member_random_keys": null}

# Scenario 3 (200 pts): Shop/pricing queries
# Input: "کمترین قیمت در این پایه برای گیاه طبیعی بلک گلد بنسای نارگل کد ۰۱۰۸ چقدر است؟"
# Output: {"message": "275000", "base_random_keys": null, "member_random_keys": null}

# Scenario 4 (300 pts): Multi-turn product discovery (max 5 exchanges)
# Scenario 5 (200 pts): Product comparison with reasoning
# Scenario 6 (100 pts): Image object recognition
# Scenario 7 (250 pts): Image-to-product mapping
# Scenario 8 (300 pts): Similar product recommendations
# Scenario 9 (300 pts): Product ranking/search results
```

## Data Model Understanding

### Core Tables (from Torob dataset)

- **base_products.parquet**: Core products with `random_key`, names, categories, brands, features, images
- **members.parquet**: Shop-specific product variants linked to base products via `base_random_key`
- **searches.parquet**: User search logs with `result_base_product_rks` arrays
- **base_views.parquet**: Product page visits linked to search results
- **final_clicks.parquet**: Conversion events from views to shop clicks
- **shops.parquet**: Shop metadata with scores, warranty status, city
- **categories.parquet**: Hierarchical product categories with parent-child relationships
- **brands.parquet**: Brand lookup table
- **cities.parquet**: Geographic data for shops

### API Contract (Critical)

```json
// Request format
{
  "chat_id": "string",           // Session identifier
  "messages": [{
    "type": "text|image",        // Message type
    "content": "string"          // Text or base64 image
  }]
}

// Response format (ALL fields required)
{
  "message": "string|null",           // User-facing response
  "base_random_keys": ["string"],     // Product IDs (max 10)
  "member_random_keys": ["string"]    // Shop product IDs (max 10)
}
```

### Response Patterns by Scenario

- **Product search**: Return `base_random_keys` with relevant products
- **Feature queries**: Return specific values in `message` field
- **Shop queries**: Return numeric data (prices, counts) in `message`
- **Comparisons**: Return reasoning in `message` + winning product in `base_random_keys`
- **Multi-turn**: Continue conversation until product identified, then return keys

### Local Development (Docker-based)

**IMPORTANT**: This project MUST be run using Docker containers. Do not attempt to run it directly with Python commands.

```bash
# Environment configuration (copy .env.example to .env)
cp .env.example .env
# Edit .env with actual Elasticsearch credentials

# Build and run with Docker Compose (REQUIRED)
docker compose up --build

# Test API endpoint (runs on port 8000)
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"chat_id": "test", "messages": [{"type": "text", "content": "ping"}]}'

# Run commands inside container (if needed)
docker compose exec api bash
# Inside container: uvicorn app.main:app --reload

# View logs for debugging
docker compose logs api -f

# Rebuild after code changes
docker compose up --build -d
```

**Note**: Always use Docker commands, not direct Python execution. The application is containerized and all dependencies, environment variables, and configurations are managed within the Docker environment.

### Cloud Deployment Setup

```bash
# Environment configuration (copy .env.example to .env)
cp .env.example .env
# Edit .env with actual Elasticsearch credentials

# Local testing with cloud backend
uvicorn app.main:app --reload

# Cloud deployment (already deployed)
# FastAPI app runs on cloud infrastructure
# Connects to managed Elasticsearch cluster
```

### Legacy Data Processing (Historical Reference)

```bash
# Note: These scripts are for historical reference only
# Current implementation uses cloud Elasticsearch directly

# Generate embeddings (legacy workflow)
cd data && python create_embeddings_turbo.py --batch-size 500 --workers 4

# Upload to Elasticsearch (one-time migration - already completed)
python upload_to_elasticsearch.py --sample --sample-size 5000 --reset-progress

# Upload members data (completed - 1,948,665 records uploaded successfully)
python data/upload_members_enhanced.py --reset-progress

# Validate embedding accuracy (legacy validation)
python final_assessment.py
```

### Performance Monitoring & Timing

```bash
# Test ProductSearchAgent with detailed timing metrics
python productFinderAgent.py

# Key timing measurements:
# - LLM query cleaning time
# - Embedding generation time
# - Elasticsearch query time
# - Total response time
# - Simple single-query testing with performance breakdown
```

### Docker Operations

```bash
# Primary development workflow (recommended)
docker compose up --build

# Alternative: Single container build and run
docker build -t tai-assistant . && docker run --rm -p 8000:8000 tai-assistant

# Execute commands inside running container
docker compose exec api bash

# View logs
docker compose logs api -f
```

## Critical Configuration

### Logging Infrastructure

- **Auto-configured**: Custom Hijri formatters with health check filtering in `app/core/logging_config.py`
- **Log location**: `logs/tai_{timestamp}.log` (created automatically)
- **Request middleware**: `RequestResponseLoggerMiddleware` logs all API interactions

### External Services

- **Elasticsearch**: Managed cloud instance at `ELASTICSEARCH_URL` (credentials in `.env`)
- **Embeddings**: Pre-computed vectors stored in Elasticsearch with 1536-dim embeddings
- **FastAPI deployment**: Cloud-hosted application connecting to Elasticsearch backend
- **Data indices**:
  - `products_embeddings`: Vector similarity search for product discovery (base products with embeddings)
  - `members`: Shop-specific pricing and availability data (1,948,665 records from 23,235 shops)
- **Query patterns**: Combine vector search on products_embeddings with pricing lookups in members index

## Development Conventions

### Code Style

- Use `from __future__ import annotations` for forward references
- Prefer type hints: `Dict[str, Any]`, `List[ChatMessage]`, `Optional[str]`
- Keep functions pure in services, impure operations in API layer
- Use Pydantic `ConfigDict(extra="forbid")` for strict validation

### File Organization

```
app/
├── main.py              # FastAPI app factory with middleware
├── schemas.py           # Pydantic models (ChatRequest, ChatMessage)
├── api/                 # Route handlers (delegate to services)
└── services/            # Pure business logic functions

data/                    # Legacy data processing scripts (historical reference)
├── *.parquet           # Source datasets (archived)
├── create_embeddings_* # Legacy embedding generation pipeline
├── upload_to_*         # One-time data migration scripts
└── parquet_embeds/     # Generated embeddings (migrated to Elasticsearch)
```

### Error Handling

- Scripts use exponential backoff retry logic with progress checkpoints
- API returns Persian error messages for user-facing failures
- All long-running operations log to dedicated files with timestamps

## Integration Points

- **Contest judge**: Expects specific response format from `/chat` endpoint
- **Product search**: Map Persian queries to `base_random_key` values using embeddings
- **Elasticsearch**: Vector similarity search backend (configured via `.env`)
- **Feature extraction**: Parse `extra_features` JSON in base products for attribute queries
- **Shop analysis**: Join base products → members → shops for pricing/availability data
- **Multi-turn state**: Track conversation context across multiple message exchanges

## Development Guidelines

- **Persian language**: All user interactions are in Farsi - handle RTL text properly
- **Exact matching**: Contest scenarios require precise output formats (no extra text)
- **Performance**: Elasticsearch queries must be fast enough for real-time chat responses
- **Error handling**: Return meaningful Persian error messages for malformed queries
- **Logging**: All interactions automatically logged via `RequestResponseLoggerMiddleware`

When extending functionality, maintain the functional approach, preserve existing datasets, and ensure all new endpoints follow the established response format patterns.
