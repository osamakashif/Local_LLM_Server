import threading
from typing import Iterator
from llama_cpp import Llama
from local_llm_server import config
from local_llm_server.inference.model_downloader import resolve_model_path

model_lock = threading.Lock()
model_path = resolve_model_path()
ACTIVE_MODEL_NAME = model_path.name

print(f"Loading {ACTIVE_MODEL_NAME} into memory...")
llm = Llama(
    model_path=str(model_path),
    n_ctx=config.N_CTX,
    n_gpu_layers=config.N_GPU_LAYERS,
    verbose=False
)
print("Model loaded successfully!")

def generate_chat_response(messages: list[dict], temperature: float = 0.7, max_tokens: int = 1024) -> str:
    with model_lock:
        response = llm.create_chat_completion(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=False
        )
        return response["choices"][0]["message"]["content"]

def generate_chat_stream(messages: list[dict], temperature: float = 0.7, max_tokens: int = 1024) -> Iterator[str]:
    with model_lock:
        stream = llm.create_chat_completion(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True
        )
        for chunk in stream:
            delta = chunk["choices"][0].get("delta", {})
            if "content" in delta and delta["content"]:
                yield delta["content"]
