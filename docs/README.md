# Tai Assistant Collaboration Guide

This document provides quick-reference guidance for anyone (human or AI) collaborating on the Tai shopping assistant codebase.

## Project Intent

- Deliver a FastAPI-based conversational shopping assistant that satisfies Torob hackathon scenarios.
- Maintain a functional-oriented code style where possible; OOP is only used when a dependency (e.g., Pydantic models) requires class definitions.
- Prioritise clarity, modularity, and contest-readiness over experimental features.

## Development Principles

- Prefer pure functions for business logic (see `app/services`). Keep side effects near the API layer.
- Validate all external inputs with Pydantic schemas in `app/schemas.py`.
- Keep responses aligned with contest specifications: fields `message`, `base_random_keys`, `member_random_keys` with each list limited to 10 items.
- Add lightweight comments only when logic would otherwise be non-obvious.
- Preserve existing datasets in `data/` and avoid mutating them from code.

## Workflow Checklist

1. Define or update request/response models in `app/schemas.py` when the API changes.
2. Add or adjust routing logic inside `app/api/` and delegate heavy lifting to `app/services/`.
3. Ensure new logic gracefully handles missing or malformed user inputs.
4. When adding infrastructure assets (Docker, deployment scripts, etc.), keep them minimal and documented in `README.md`.
5. Before finalising changes, run formatting or linting commands that are available in the environment (e.g., `ruff`, `black`, or `python -m compileall app`).

## Scenario Roadmap

- **Scenario 0 (sanity checks):** Already implemented in `app/services/chat_logic.py`.
- **Data Infrastructure:** Cloud Elasticsearch deployment with two main indices:
  - `products_embeddings`: Base products with 1536-dim vector embeddings for similarity search
  - `members`: Shop-specific product variants (1,948,665 records from 23,235 shops) for pricing queries
- **Upcoming work:** Expand natural-language understanding, map queries to base/member product keys using Elasticsearch indices, and implement dialogue management for multi-turn flows.

## Communication Tips

- When interacting with future AI helpers, reference this document so they follow the established conventions.
- Provide explicit expectations (e.g., "no new dependencies", "update docker-compose"), and ask for validation steps when appropriate.
- Keep pull requests diff-focused: describe what changed, why, and how to test.

Adhering to these notes will keep Tai's development consistent and contest-ready.
