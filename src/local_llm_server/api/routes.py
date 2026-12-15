from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from local_llm_server.api.schemas import ChatRequest, ChatResponse
from local_llm_server.inference.model_loader import (
    ACTIVE_MODEL_NAME,
    generate_chat_response,
    generate_chat_stream,
)

router = APIRouter()

@router.get("/health")
def health_check():
    return {"status": "online"}

@router.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": ACTIVE_MODEL_NAME,
                "object": "model",
                "owned_by": "local"
            }
        ]
    }

@router.post("/v1/chat/completions", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest):
    try:
        formatted_messages = [msg.model_dump() for msg in request.messages]

        if request.stream:
            token_generator = generate_chat_stream(
                messages=formatted_messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens
            )
            return StreamingResponse(token_generator, media_type="text/plain")

        reply_text = generate_chat_response(
            messages=formatted_messages,
            temperature=request.temperature,
            max_tokens=request.max_tokens
        )
        return ChatResponse(reply=reply_text)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
