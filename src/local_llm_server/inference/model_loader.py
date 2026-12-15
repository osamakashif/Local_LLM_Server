import json
import threading
from typing import Any, Iterator, Optional, Union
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
    verbose=False,
)
print("Model loaded successfully!")


def generate_chat_response(
    messages: list[dict[str, Any]],
    temperature: float = 0.7,
    top_p: float = 1.0,
    max_tokens: Optional[int] = 1024,
    stop: Optional[Union[str, list[str]]] = None,
) -> dict[str, Any]:
    with model_lock:
        response = llm.create_chat_completion(
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            stop=stop,
            stream=False,
        )
        response["model"] = ACTIVE_MODEL_NAME
        return response


def generate_chat_stream(
    messages: list[dict[str, Any]],
    temperature: float = 0.7,
    top_p: float = 1.0,
    max_tokens: Optional[int] = 1024,
    stop: Optional[Union[str, list[str]]] = None,
) -> Iterator[str]:
    with model_lock:
        stream = llm.create_chat_completion(
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            stop=stop,
            stream=True,
        )
        for chunk in stream:
            chunk["model"] = ACTIVE_MODEL_NAME
            yield f"data: {json.dumps(chunk)}\n\n"
        yield "data: [DONE]\n\n"
