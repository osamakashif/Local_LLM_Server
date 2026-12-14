from llama_cpp import Llama

# Load the model (set n_gpu_layers=-1 to offload all layers to GPU)
llm = Llama(
    model_path="./models/Qwen3.5-4B-Q5_K_M.gguf",
    n_ctx=4096,
    n_gpu_layers=-1,
    verbose=False
)

# Generate a chat response
response = llm.create_chat_completion(
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Write a basic Python function calculating factorials."}
    ]
)

print(response["choices"][0]["message"]["content"])
