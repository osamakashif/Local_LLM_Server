"""FastAPI application entry point for the Local LLM Server."""

from fastapi import FastAPI
from local_llm_server.api.routes import router

app = FastAPI(title="Local LLM Server")

app.include_router(router)
