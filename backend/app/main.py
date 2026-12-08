from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api import documents, health, queries
from backend.app.core.config import settings
from backend.app.core.logging import logger
from backend.app.core.telemetry import setup_telemetry
from backend.app.db.connection import db_manager


# Define the lifespan context manager BEFORE creating the app
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup logic
    logger.info("Starting up microservice...")
    setup_telemetry()
    db_manager.initialize_pool()
    yield
    # Shutdown logic
    logger.info("Shutting down microservice...")
    if db_manager.pool:
        db_manager.pool.closeall()


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.APP_NAME,
        version=settings.APP_VERSION,
        description="Enterprise Document Intelligence API powered by FastAPI and LlamaIndex",
        lifespan=lifespan,
    )

    # CORS Configuration
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-API-Key"],
    )

    # Include Routers
    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(queries.router)

    return app


app = create_app()
