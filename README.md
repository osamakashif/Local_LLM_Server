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
└── requirements.txt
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

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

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
| `N_GPU_LAYERS` | `-1` | Layers to offload to GPU (`-1` = all, `0` = CPU only) |

## API Endpoints

* `GET /health` — Check if the server is online
* `GET /v1/models` — View the currently loaded model
* `POST /v1/chat/completions` — Generate a chat reply (`"stream": true` or `false`)
* `GET /docs` — Interactive Swagger API documentation

### Example Request

**Windows (`cmd.exe`):**
```cmd
curl -X POST http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Hello!\"}],\"stream\":false}"
```

**Linux / macOS / Git Bash:**
```bash
curl -X POST http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{"messages":[{"role":"user","content":"Hello!"}],"stream":false}'
```
