"""HTTP routes implementing OpenAI-compatible model and chat completion endpoints."""

import time
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from local_llm_server.api.schemas import (
    ChatCompletionRequest,
    ChatCompletionResponse,
)
from local_llm_server.inference.model_loader import (
    ACTIVE_MODEL_NAME,
    generate_chat_response,
    generate_chat_stream,
)

router = APIRouter()
SERVER_START_TIME = int(time.time())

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
                "created": SERVER_START_TIME,
                "owned_by": "local",
            }
        ],
    }


@router.post("/v1/chat/completions", response_model=ChatCompletionResponse)
def chat_endpoint(request: ChatCompletionRequest):
    try:
        formatted_messages = [msg.model_dump(exclude_none=True) for msg in request.messages]

        if request.stream:
            sse_generator = generate_chat_stream(
                messages=formatted_messages,
                temperature=request.temperature,
                top_p=request.top_p,
                max_tokens=request.max_tokens,
                stop=request.stop,
            )
            return StreamingResponse(
                sse_generator,
                media_type="text/event-stream",
                headers={
                    "Cache-Control": "no-cache",
                    "Connection": "keep-alive",
                    "X-Accel-Buffering": "no",
                },
            )

        return generate_chat_response(
            messages=formatted_messages,
            temperature=request.temperature,
            top_p=request.top_p,
            max_tokens=request.max_tokens,
            stop=request.stop,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
