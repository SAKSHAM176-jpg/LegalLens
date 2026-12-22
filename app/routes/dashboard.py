"""HTML pages, status and settings."""
from pathlib import Path

from fastapi import APIRouter, Depends, Request
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from app.dependencies import Services, get_services
from app.errors import AppError

router = APIRouter()
templates = Jinja2Templates(directory=Path(__file__).resolve().parent.parent / "templates")


def page(request: Request, name: str, **context):
    return templates.TemplateResponse(request, name, context)


@router.get("/", include_in_schema=False)
def landing(request: Request):
    return page(request, "index.html")


@router.get("/dashboard", include_in_schema=False)
def dashboard(request: Request):
    return page(request, "dashboard.html", active="dashboard")


@router.get("/workspace/{document_id}", include_in_schema=False)
def workspace(request: Request, document_id: str, services: Services = Depends(get_services)):
    doc = services.documents.get(document_id)
    return page(request, "workspace.html", document=doc, active="documents")


@router.get("/insights/{document_id}", include_in_schema=False)
def insights_page(request: Request, document_id: str, services: Services = Depends(get_services)):
    doc = services.documents.get(document_id)
    return page(request, "insights.html", document=doc, active="documents")


@router.get("/settings", include_in_schema=False)
def settings_page(request: Request):
    return page(request, "settings.html", active="settings")


class SettingsUpdate(BaseModel):
    top_k: int = Field(ge=1, le=10)
    rerank_enabled: bool
    query_rewrite_enabled: bool


@router.get("/api/settings")
def read_settings(services: Services = Depends(get_services)):
    return services.options()


@router.put("/api/settings")
def write_settings(body: SettingsUpdate, services: Services = Depends(get_services)):
    services.db.set_app_settings(body.model_dump())
    return services.options()


@router.get("/api/status")
def status(check_groq: bool = False, services: Services = Depends(get_services)):
    """Connection health. Returns no URLs or keys."""
    cfg = services.settings
    try:
        qdrant = {"ok": True, **services.store.ping()}
    except AppError as exc:
        qdrant = {"ok": False, "error": exc.message}
    qdrant["mode"] = services.store.mode
    groq = {"configured": services.llm.configured, "model": cfg.groq_model, "ok": None}
    if check_groq:
        try:
            services.llm.ping()
            groq["ok"] = True
        except AppError as exc:
            groq |= {"ok": False, "error": exc.message}
    documents = services.db.list_documents()
    return {
        "version": "1.0.0", "qdrant": qdrant, "groq": groq,
        "models": {"embedding": cfg.embedding_model, "reranker": cfg.reranker_model},
        "storage": {"documents": len(documents), "bytes": sum(d["size_bytes"] for d in documents),
                    "conversations": len(services.db.list_conversations(limit=10000)),
                    "max_upload_mb": cfg.max_upload_mb, "max_pages": cfg.max_pages},
    }
