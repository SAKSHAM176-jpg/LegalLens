from fastapi import APIRouter, BackgroundTasks, Depends, File, Query, Response, UploadFile
from fastapi.responses import FileResponse

from app.dependencies import Services, get_services
from app.errors import ConflictError, ValidationError
from app.services import pdf_processor

router = APIRouter(prefix="/api/documents", tags=["documents"])


def public(doc: dict) -> dict:
    return {k: v for k, v in doc.items() if k not in ("sha256", "owner_id")}


def ready_document(services: Services, document_id: str) -> dict:
    doc = services.documents.get(document_id)
    if doc["status"] != "ready":
        raise ConflictError("This document is not ready yet.")
    return doc


@router.post("/upload", status_code=202)
def upload(background: BackgroundTasks, file: UploadFile = File(...), services: Services = Depends(get_services)):
    limit = services.settings.max_upload_mb * 1024 * 1024
    data = file.file.read(limit + 1)  # never read more than the limit into memory
    if len(data) > limit:
        raise ValidationError(f"The file is larger than {services.settings.max_upload_mb} MB.", 413)
    doc = services.documents.register(file.filename or "", data)
    background.add_task(services.documents.process, doc["id"])
    return public(doc)


@router.get("")
def list_documents(services: Services = Depends(get_services)):
    return [public(d) for d in services.db.list_documents()]


@router.get("/{document_id}")
def get_document(document_id: str, services: Services = Depends(get_services)):
    return public(services.documents.get(document_id))


@router.delete("/{document_id}", status_code=204)
def delete_document(document_id: str, services: Services = Depends(get_services)):
    services.documents.delete(document_id)


@router.get("/{document_id}/file")
def original_file(document_id: str, services: Services = Depends(get_services)):
    doc = services.documents.get(document_id)
    return FileResponse(services.documents.file_path(document_id), media_type="application/pdf",
                        filename=doc["name"], content_disposition_type="inline")


@router.get("/{document_id}/pages/{page_number}.png")
def page_image(document_id: str, page_number: int, zoom: float = Query(1.5, ge=0.5, le=3.0),
               services: Services = Depends(get_services)):
    png = pdf_processor.render_page(services.documents.file_path(document_id), page_number, zoom)
    return Response(png, media_type="image/png", headers={"Cache-Control": "private, max-age=3600"})


@router.get("/{document_id}/highlights")
def highlights(document_id: str, page: int, chunk: int, services: Services = Depends(get_services)):
    """Where a stored chunk sits on its page. The text comes from Qdrant, not from the client."""
    ready_document(services, document_id)
    match = next((h for h in services.store.all_chunks(document_id)
                  if h.chunk_index == chunk and h.page_number == page), None)
    if not match:
        return {"rects": []}
    return {"rects": pdf_processor.find_highlights(services.documents.file_path(document_id), page, match.text)}
