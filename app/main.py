from __future__ import annotations

import logging
import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.chat import router as chat_router
from app.api.logs import router as logs_router
from app.core.logging_config import configure_logging
from app.core.request_logging import RequestResponseLoggerMiddleware
from app.services.product_search import initialize_search_system

APP_METADATA = {
    "title": "Tai Shopping Assistant",
    "description": (
        "Conversational shopping assistant prototype for the Torob hackathon."
    ),
    "version": "0.1.0",
}


LOG_FILE_PATH = configure_logging()
logger = logging.getLogger(__name__)


def _resolve_allowed_origins() -> list[str]:
    raw_origins = os.getenv("FRONTEND_ALLOWED_ORIGINS")
    if raw_origins:
        return [origin.strip() for origin in raw_origins.split(",") if origin.strip()]
    return [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "https://tai.meower1.dev",
    ]


def create_application() -> FastAPI:
    app = FastAPI(**APP_METADATA)
    app.include_router(chat_router)
    app.include_router(logs_router)
    app.add_middleware(RequestResponseLoggerMiddleware)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_resolve_allowed_origins(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health", tags=["health"])
    async def healthcheck() -> dict[str, str]:
        return {"status": "ok"}

    @app.on_event("startup")
    async def log_startup() -> None:
        logger.info("Application startup complete - logging to %s", LOG_FILE_PATH)
        # Initialize the search system
        if initialize_search_system():
            logger.info("Product search system initialized successfully")
        else:
            logger.warning(
                "Failed to initialize product search system - product search will be disabled"
            )

    return app


app = create_application()
