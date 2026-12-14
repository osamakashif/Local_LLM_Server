import threading
from llama_cpp import Llama

# Lock ensures only one thread accesses the model at a time
model_lock = threading.Lock()

print("Loading model into memory...")
llm = Llama(
    model_path="./models/Qwen3.5-4B-Q5_K_M.gguf",
    n_ctx=4096,
    n_gpu_layers=-1,
    verbose=False
)
print("Model loaded successfully!")

def generate_chat_response(messages: list[dict], temperature: float = 0.7, max_tokens: int = 1024) -> str:
    with model_lock:
        response = llm.create_chat_completion(
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens
        )
        return response["choices"][0]["message"]["content"]
