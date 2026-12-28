"""Environment configuration.

Resolves the repository root directory, copies `.env.example` to `.env` if no
`.env` file exists yet, and loads the environment variables.
"""

import os
import shutil
from pathlib import Path

# Resolve repository root (src/local_llm_server/config.py -> repo root)
BASE_DIR = Path(__file__).resolve().parents[2]
env_path = BASE_DIR / ".env"
example_path = BASE_DIR / ".env.example"

# Bootstrap a local .env from .env.example on first run
if not env_path.exists() and example_path.exists():
    shutil.copy(example_path, env_path)
    print("Created default .env file from .env.example")

if env_path.exists():
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, val = line.split("=", 1)
            os.environ.setdefault(key.strip(), val.strip())

MODELS_DIR = Path(os.getenv("MODELS_DIR", BASE_DIR / "models"))
MODEL_FILENAME = os.getenv("MODEL_FILENAME", "Qwen3.5-4B-Q5_K_M.gguf")
MODEL_DOWNLOAD_URL = os.getenv(
    "MODEL_DOWNLOAD_URL",
    "https://huggingface.co"
)
DOWNLOAD_API_TOKEN = os.getenv("DOWNLOAD_API_TOKEN", "")
N_CTX = int(os.getenv("N_CTX", "4096"))
N_GPU_LAYERS = int(os.getenv("N_GPU_LAYERS", "0"))  # 0 = CPU only, -1 = offload all layers to GPU
