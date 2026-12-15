from fastapi import FastAPI
from local_llm_server.routes import router

app = FastAPI(title="Local LLM Server")

app.include_router(router)
