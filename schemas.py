from pydantic import BaseModel, Field
from typing import List

class ChatMessage(BaseModel):
    role: str = Field(..., example="user")
    content: str = Field(..., example="Write a basic Python function calculating factorials.")

class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, gt=0)
    stream: bool = Field(default=False)

class ChatResponse(BaseModel):
    reply: str
