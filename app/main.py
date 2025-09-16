from __future__ import annotations

from fastapi import FastAPI

from app.api.chat import router as chat_router

APP_METADATA = {
    "title": "Tai Shopping Assistant",
    "description": ("Conversational shopping assistant prototype for the Torob hackathon."),
    "version": "0.1.0",
}


def create_application() -> FastAPI:
    app = FastAPI(**APP_METADATA)
    app.include_router(chat_router)

    @app.get("/health", tags=["health"])
    async def healthcheck() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_application()
