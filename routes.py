from fastapi import APIRouter, HTTPException
from schemas import ChatRequest, ChatResponse
from model_loader import generate_chat_response

router = APIRouter()

@router.get("/health")
def health_check():
    return {"status": "online"}

@router.post("/v1/chat/completions", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest):
    try:
        formatted_messages = [msg.model_dump() for msg in request.messages]
        reply_text = generate_chat_response(
            messages=formatted_messages,
            temperature=request.temperature,
            max_tokens=request.max_tokens
        )
        return ChatResponse(reply=reply_text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
