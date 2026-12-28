# Local LLM Server

A lightweight, OpenAI-compatible local LLM server powered by **FastAPI** and **`llama-cpp-python`**. It automatically downloads, verifies, and serves `.gguf` models over HTTP.

## Project Structure

```text
local-llm-server/
├── models/
├── src/
│   └── local_llm_server/
│       ├── __init__.py
│       ├── main.py
│       ├── config.py
│       ├── api/
│       │   ├── __init__.py
│       │   ├── routes.py
│       │   └── schemas.py
│       └── inference/
│           ├── __init__.py
│           ├── model_loader.py
│           └── model_downloader.py
├── .env.example
├── .gitignore
├── README.md
├── requirements.txt
├── requirements-precompiled-cpu.txt
└── requirements-precompiled-cuda.txt
```

<details>
<summary><strong>File Descriptions</strong></summary>

| File / Folder | Description |
| :--- | :--- |
| `main.py` | FastAPI app entry point |
| `config.py` | Environment settings & `.env` loader |
| `api/routes.py` | API endpoints (`/health`, `/v1/models`, `/v1/chat/completions`) |
| `api/schemas.py` | Pydantic request/response models |
| `inference/model_loader.py` | Model loading, thread lock, and generation |
| `inference/model_downloader.py` | GGUF verification & HTTP downloader |
| `models/` | Auto-created directory for `.gguf` weights |

</details>

## Quick Start

1. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows: .venv\Scripts\activate
   # Linux/macOS: source .venv/bin/activate
   ```

2. **Install dependencies (choose the option that matches your hardware):**

  * **Option A - Standard CPU (Recommended, pre-compiled):**
    ```bash
    pip install -r requirements-precompiled-cpu.txt
    ```
    *(Requires Python 3.10+. Installs pre-built binary wheels with no C++ compiler required.)*

  * **Option B - NVIDIA GPU (Pre-compiled CUDA 12.4):**
    ```bash
    pip install -r requirements-precompiled-cuda.txt
    ```
    *(Requires Python 3.10+. Installs pre-built binary wheels with no C++ compiler required. If you use CUDA 12.1 or 12.5, replace `cu124` with `cu121` or `cu125` in `requirements-precompiled-cuda.txt` before installing.)*

  * **Option C - Compile from Source (Latest version / Apple Silicon Metal / Custom):**
    ```bash
    pip install -r requirements.txt
    ```
    *(Requires a local C/C++ compiler such as MSVC/CMake on Windows, Xcode Command Line Tools on macOS, or `build-essential` on Linux. To enable hardware acceleration when compiling from source, set `CMAKE_ARGS` before installing - for example: `CMAKE_ARGS="-DGGML_METAL=on" pip install -r requirements.txt` on macOS.)*

3. **Run the server:**
   ```bash
   uvicorn local_llm_server.main:app --app-dir src --host 0.0.0.0 --port 8000
   ```
   *(On first run, `.env` is auto-created from `.env.example` and the model is downloaded to `./models`.)*

## Configuration (`.env`)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `MODELS_DIR` | `./models` | Folder where `.gguf` files are stored |
| `MODEL_FILENAME` | `Qwen3.5-4B-Q5_K_M.gguf` | Model filename to load or download |
| `MODEL_DOWNLOAD_URL` | `https://huggingface.co...` | Direct download URL for the model |
| `DOWNLOAD_API_TOKEN` | *(empty)* | Optional Bearer token for gated models |
| `N_CTX` | `4096` | Context window size |
| `N_GPU_LAYERS` | `0` | Layers to offload to GPU (`0` = CPU only, `-1` = All layers) |

> **GPU Users:** If you installed `requirements-precompiled-cuda.txt` or compiled with GPU support, set `N_GPU_LAYERS=-1` in your `.env` file to offload model layers to your GPU.

## API Endpoints

* `GET /health` - Check if the server is online
* `GET /v1/models` - View the currently loaded model
* `POST /v1/chat/completions` - Generate an OpenAI-compatible chat completion (`"stream": true` for SSE or `false` for JSON)
* `GET /docs` - Interactive Swagger API documentation


### 1. Standard `curl` Commands (Full OpenAI JSON Response)

* **Windows (`cmd.exe`):**
  ```cmd
  curl -X POST http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\":\"local-model\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}],\"stream\":false}"
  ```

* **Linux / macOS / Git Bash:**
  ```bash
  curl -X POST http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{"model":"local-model","messages":[{"role":"user","content":"Hello!"}],"stream":false}'
  ```

**Example JSON Response (`"stream": false`):**
```json
{
  "id": "chatcmpl-1234567890",
  "object": "chat.completion",
  "created": 1734260000,
  "model": "Qwen3.5-4B-Q5_K_M.gguf",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "Hello! How can I help you today?"
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 12,
    "completion_tokens": 9,
    "total_tokens": 21
  }
}
```

### 2. Direct CLI One-Liners (Prints Reply Text Only)

#### Non-Streaming (`"stream": false`)

* **Windows (`cmd.exe` with `curl` + Python):**
  ```cmd
  curl -s -X POST http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}]}" | python -X utf8 -c "import sys, json; print(json.load(sys.stdin)['choices'][0]['message']['content'])"
  ```

* **Windows PowerShell (`Invoke-RestMethod`):**
  ```powershell
  (Invoke-RestMethod -Uri http://localhost:8000/v1/chat/completions -Method Post -ContentType "application/json" -Body '{"messages":[{"role":"user","content":"Hello!"}]}').choices[0].message.content
  ```

* **Linux / macOS (`curl` + `jq`):**
  ```bash
  curl -s -X POST http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{"messages":[{"role":"user","content":"Hello!"}]}' | jq -r '.choices[0].message.content'
  ```

  #### Streaming (`"stream": true`)
  
* **Windows (`cmd.exe` with `curl -N` + Python):**
  ```cmd
  curl -N -s -X POST http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Explain recursion in three short sentences.\"}],\"stream\":true}" | python -X utf8 -c "import sys, json; [print(json.loads(l[6:])['choices'][0]['delta'].get('content', ''), end='', flush=True) for l in sys.stdin if l.startswith('data: ') and l.strip() != 'data: [DONE]']; print()"
  ```

* **Linux / macOS / Git Bash (`curl -N` + Python):**
  ```bash
  curl -N -s -X POST http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{"messages":[{"role":"user","content":"Explain recursion in three short sentences."}],"stream":true}' | python3 -c "import sys, json; [print(json.loads(l[6:])['choices'][0]['delta'].get('content', ''), end='', flush=True) for l in sys.stdin if l.startswith('data: ') and l.strip() != 'data: [DONE]']; print()"
  ```
