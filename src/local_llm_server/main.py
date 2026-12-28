"""FastAPI application entry point for the Local LLM Server.

Initializes the FastAPI application instance and mounts the OpenAI-compatible API router.
"""

from fastapi import FastAPI
from local_llm_server import __version__
from local_llm_server.api.routes import router

app = FastAPI(title="Local LLM Server", version=__version__)

app.include_router(router)
