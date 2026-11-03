"""
LabelLens FastAPI Application Entrypoint.
Provides REST API for Tabular Dataset Ingestion, Job Orchestration, and Signal Analysis.
"""

from fastapi import FastAPI, APIRouter
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from backend.app.config import settings
from backend.app.api.datasets import router as datasets_router
from backend.app.api.jobs import router as jobs_router


def create_app() -> FastAPI:
    """Instantiate and configure the FastAPI application."""
    app = FastAPI(
        title=settings.API_TITLE,
        version=settings.API_VERSION,
        description=settings.API_DESCRIPTION,
        docs_url="/docs",
        redoc_url="/redoc",
    )

    # Configure CORS for React frontend (localhost:5173 / localhost:3000)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.CORS_ORIGINS,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 1. Mount direct TASK 1 API contract routes (/datasets and /jobs)
    app.include_router(datasets_router)
    app.include_router(jobs_router)

    # 2. Mount /api prefixed routes for frontend client compatibility
    api_router = APIRouter(prefix="/api")
    api_router.include_router(datasets_router)
    api_router.include_router(jobs_router)
    app.include_router(api_router)

    # 3. Mount /v1 prefixed routes for official versioned API contract (T1.6)
    v1_router = APIRouter(prefix="/v1")
    v1_router.include_router(datasets_router)
    v1_router.include_router(jobs_router)
    app.include_router(v1_router)

    @app.get("/", tags=["Health"])
    async def root():
        """Root status and API version metadata."""
        return {
            "name": settings.API_TITLE,
            "version": settings.API_VERSION,
            "status": "online",
            "docs": "/docs",
        }

    @app.get("/health", tags=["Health"])
    async def health_check():
        """Health check endpoint for monitoring."""
        return {"status": "healthy", "service": "labellens-backend"}

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.app.main:app", host=settings.HOST, port=settings.PORT, reload=True)
