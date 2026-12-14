from fastapi import FastAPI
from routes import router

app = FastAPI(title="Local LLM Server")

app.include_router(router)
