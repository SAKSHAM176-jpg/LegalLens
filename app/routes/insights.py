from fastapi import APIRouter, BackgroundTasks, Depends

from app.dependencies import Services, get_services
from app.errors import ServiceUnavailable
from app.routes.documents import ready_document

router = APIRouter(prefix="/api/documents/{document_id}/insights", tags=["insights"])


@router.get("")
def get_insights(document_id: str, services: Services = Depends(get_services)):
    services.documents.get(document_id)
    row = services.db.get_insights(document_id)
    if not row:
        return {"status": "not_generated", "sections": {}, "error": None}
    return {"status": row["status"], "sections": row["data"], "error": row["error"], "updated_at": row["updated_at"]}


@router.post("", status_code=202)
def generate_insights(document_id: str, background: BackgroundTasks, refresh: bool = False,
                      services: Services = Depends(get_services)):
    ready_document(services, document_id)
    if not services.llm.configured:
        raise ServiceUnavailable("GROQ_API_KEY is not set. Add it to your .env file and restart.")
    row = services.db.get_insights(document_id)
    if row and (row["status"] == "generating" or (row["status"] == "ready" and not refresh)):
        return {"status": row["status"]}
    keep = row["data"] if row and row["status"] == "failed" and not refresh else {}
    services.db.save_insights(document_id, "generating", keep)
    background.add_task(services.insights.generate, document_id, services.options()["rerank_enabled"])
    return {"status": "generating"}
