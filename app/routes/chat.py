from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field

from app.dependencies import Services, get_services
from app.errors import NotFoundError
from app.routes.documents import ready_document

router = APIRouter(prefix="/api", tags=["chat"])


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    conversation_id: str | None = None


def owned_conversation(services: Services, conversation_id: str, document_id: str) -> dict:
    """A conversation can only be used with the document it was created for."""
    conversation = services.db.get_conversation(conversation_id)
    if not conversation or conversation["document_id"] != document_id:
        raise NotFoundError("Conversation not found for this document.")
    return conversation


@router.post("/chat/{document_id}")
def chat(document_id: str, body: ChatRequest, services: Services = Depends(get_services)):
    ready_document(services, document_id)
    history = []
    if body.conversation_id:
        owned_conversation(services, body.conversation_id, document_id)
        history = services.db.get_messages(body.conversation_id)
    result = services.rag.ask(document_id, body.question, history, services.options())
    conversation_id = body.conversation_id or services.db.create_conversation(document_id)["id"]
    meta = {k: v for k, v in result.items() if k != "answer"}
    services.db.add_exchange(conversation_id, body.question.strip(), result["answer"], meta)
    return {"conversation_id": conversation_id, **result}


@router.get("/conversations")
def recent_conversations(services: Services = Depends(get_services)):
    return services.db.list_conversations(limit=50)


@router.delete("/conversations")
def clear_conversations(services: Services = Depends(get_services)):
    return {"deleted": services.db.clear_conversations()}


@router.get("/conversations/{document_id}")
def document_conversations(document_id: str, services: Services = Depends(get_services)):
    services.documents.get(document_id)
    return services.db.list_conversations(document_id)


@router.post("/conversations/{document_id}", status_code=201)
def new_conversation(document_id: str, services: Services = Depends(get_services)):
    ready_document(services, document_id)
    return services.db.create_conversation(document_id)


@router.get("/conversations/{document_id}/{conversation_id}")
def messages(document_id: str, conversation_id: str, services: Services = Depends(get_services)):
    conversation = owned_conversation(services, conversation_id, document_id)
    return {**conversation, "messages": services.db.get_messages(conversation_id)}


@router.delete("/conversations/{conversation_id}", status_code=204)
def delete_conversation(conversation_id: str, services: Services = Depends(get_services)):
    if not services.db.delete_conversation(conversation_id):
        raise NotFoundError("Conversation not found.")
