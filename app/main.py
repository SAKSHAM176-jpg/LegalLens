"""LegalLens application factory.  Run:  uvicorn app.main:app"""
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.config import Settings, get_settings
from app.dependencies import build_services
from app.errors import AppError
from app.routes import chat, dashboard, documents, insights

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)

CSP = "default-src 'self'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"


def create_app(settings: Settings | None = None, **overrides) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.services = build_services(settings, **overrides)
        app.state.services.db.fail_interrupted_jobs()
        yield
        app.state.services.store.close()

    app = FastAPI(title="LegalLens", version="1.0.0", lifespan=lifespan)

    @app.middleware("http")
    async def security(request: Request, call_next):
        # No accounts yet, so stop other websites from calling a locally running instance.
        origin = request.headers.get("origin")
        if request.method not in ("GET", "HEAD") and origin and urlsplit(origin).netloc != request.headers.get("host"):
            return JSONResponse({"detail": "Cross-origin requests are not allowed."}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path not in ("/docs", "/redoc"):  # API docs load assets from a CDN
            response.headers["Content-Security-Policy"] = CSP
        return response

    app.add_middleware(TrustedHostMiddleware, allowed_hosts=settings.allowed_hosts.split(","))

    @app.exception_handler(AppError)
    async def app_error(_: Request, exc: AppError):
        headers = {}
        if exc.extra.get("retry_after"):
            headers["Retry-After"] = str(int(exc.extra["retry_after"]) + 1)
        return JSONResponse({"detail": exc.message, **exc.extra}, status_code=exc.status_code, headers=headers)

    app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")
    for module in (dashboard, documents, chat, insights):
        app.include_router(module.router)
    return app


app = create_app()
