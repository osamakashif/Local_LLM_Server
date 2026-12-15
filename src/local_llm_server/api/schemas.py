"""OpenAI-compatible Pydantic request and response schemas."""

from typing import List, Optional, Union
from pydantic import BaseModel, ConfigDict, Field


class ChatMessage(BaseModel):
    role: str = Field(..., examples=["user"])
    content: Optional[str] = Field(
        default="",
        examples=["Write a basic Python function calculating factorials."]
    )


class ChatCompletionRequest(BaseModel):
    # Ignore extra OpenAI SDK parameters (e.g., presence_penalty, user) without failing validation
    model_config = ConfigDict(extra="ignore")

    model: Optional[str] = Field(default=None)
    messages: List[ChatMessage]
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    max_tokens: Optional[int] = Field(default=1024, gt=0)
    stream: bool = Field(default=False)
    stop: Optional[Union[str, List[str]]] = Field(default=None)


class ChatCompletionChoice(BaseModel):
    index: int
    message: ChatMessage
    finish_reason: Optional[str] = None


class UsageInfo(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[ChatCompletionChoice]
    usage: Optional[UsageInfo] = None
