"""Automated GGUF model downloader with disk-space checks and header validation."""

import shutil
import urllib.request
from pathlib import Path
from local_llm_server import config

SAFETY_BUFFER_BYTES = 500 * 1024 * 1024  # Leave 500 MB free space buffer on disk
GGUF_FILE_SIGNATURE = b"GGUF"

def _build_request(url: str, method: str = "GET") -> urllib.request.Request:
    """Construct an HTTP request with optional Bearer token authorization.

    Args:
        url: Target download or metadata URL.
        method: HTTP verb to use (e.g., `"GET"` or `"HEAD"`).

    Returns:
        Configured `urllib.request.Request` instance.
    """
    headers = {}
    if config.DOWNLOAD_API_TOKEN:
        headers["Authorization"] = f"Bearer {config.DOWNLOAD_API_TOKEN}"
    return urllib.request.Request(url, headers=headers, method=method)


def _is_valid_gguf(file_path: Path) -> bool:
    """Verify the 4-byte GGUF magic header to catch truncated or invalid files.

    Args:
        file_path: Path to the local candidate `.gguf` file.

    Returns:
        True if the file begins with the `GGUF` signature, False otherwise.
    """
    try:
        with open(file_path, "rb") as f:
            return f.read(4) == GGUF_FILE_SIGNATURE
    except Exception:
        return False


def _has_enough_disk_space(url: str, target_dir: Path) -> bool:
    """Check whether the target filesystem has enough free space for the model.

    Sends a `HEAD` request to determine `Content-Length` and compares it plus a 500 MB safety buffer against available disk space.

    Args:
        url: Remote model download URL.
        target_dir: Local directory where the model will be saved.

    Returns:
        True if enough free space is available or size cannot be determined;
        False if disk space is confirmed insufficient.
    """
    try:
        req = _build_request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=10) as resp:
            content_length = resp.headers.get("Content-Length")
            if not content_length:
                print("Warning: Server did not report file size. Proceeding...")
                return True

            required_bytes = int(content_length) + SAFETY_BUFFER_BYTES
            free_bytes = shutil.disk_usage(target_dir).free

            if free_bytes < required_bytes:
                print(f"Insufficient disk space: Need ~{required_bytes / (1024**3):.2f} GB, only {free_bytes / (1024**3):.2f} GB free.")
                return False
            return True
    except Exception as e:
        print(f"Could not verify remote file size ({e}). Attempting download anyway...")
        return True

def _download_with_progress(url: str, dest: Path) -> None:
    """Stream a remote model binary to disk while printing a CLI progress bar.

    Args:
        url: Remote model download URL.
        dest: Local temporary destination file path.

    Raises:
        ValueError: If the server returns an HTML page instead of binary data (e.g., an authentication wall or 404 page).
    """
    req = _build_request(url, method="GET")
    with urllib.request.urlopen(req, timeout=30) as resp:
        # Guard against gated/missing Hugging Face URLs returning an HTML login or 404 page
        content_type = resp.headers.get("Content-Type", "").lower()
        if "text/html" in content_type:
            raise ValueError(f"URL returned an HTML webpage instead of a model binary (Content-Type: {content_type}).")

        total_size = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        chunk_size = 1024 * 1024  # 1 MB chunks

        with open(dest, "wb") as out_file:
            while chunk := resp.read(chunk_size):
                out_file.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    percent = (downloaded / total_size) * 100
                    filled = int(30 * downloaded // total_size)
                    bar = "=" * filled + "-" * (30 - filled)
                    print(
                        f"\rDownloading: [{bar}] {percent:5.1f}% "
                        f"({downloaded / (1024**2):.1f}/{total_size / (1024**2):.1f} MB)",
                        end="",
                        flush=True,
                    )
    print()


def resolve_model_path() -> Path:
    """Locate, download, or fall back to a valid local GGUF model file.

    Resolution order:
        1. Reuse `MODELS_DIR / MODEL_FILENAME` if it exists and passes GGUF
           header verification (deleting it if corrupted).
        2. Download from `MODEL_DOWNLOAD_URL` into a `.tmp` file and atomically
           promote it once verified.
        3. Fall back to the first valid `*.gguf` file found in `MODELS_DIR`.

    Returns:
        Path to a verified `.gguf` model file ready for loading.

    Raises:
        FileNotFoundError: If the configured model cannot be found or downloaded
            and no valid fallback `.gguf` files exist locally.
    """
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target_path = config.MODELS_DIR / config.MODEL_FILENAME

    # 1. Reuse existing local model if it passes GGUF header verification
    if config.MODEL_FILENAME and target_path.is_file():
        if _is_valid_gguf(target_path):
            print(f"Found configured model: {target_path}")
            return target_path
        else:
            print(f"Warning: Local file '{target_path}' is corrupted/invalid. Removing...")
            target_path.unlink()

    # 2. Download to a .tmp staging file and atomically promote only after GGUF verification
    if config.MODEL_FILENAME and config.MODEL_DOWNLOAD_URL:
        if _has_enough_disk_space(config.MODEL_DOWNLOAD_URL, config.MODELS_DIR):
            print(f"Fetching '{config.MODEL_FILENAME}'...")
            temp_path = target_path.with_suffix(".tmp")
            try:
                _download_with_progress(config.MODEL_DOWNLOAD_URL, temp_path)

                if not _is_valid_gguf(temp_path):
                    raise ValueError("Downloaded file is not a valid GGUF model (missing GGUF magic header).")

                temp_path.replace(target_path)
                print(f"Download complete: {target_path}")
                return target_path
            except Exception as e:
                print(f"\nDownload failed: {e}")
                if temp_path.exists():
                    temp_path.unlink()

    # 3. Fallback to any valid .gguf file already present in MODELS_DIR
    for candidate in sorted(config.MODELS_DIR.glob("*.gguf")):
        if _is_valid_gguf(candidate):
            print(f"Falling back to local model: {candidate}")
            return candidate

    raise FileNotFoundError(
        f"Model '{config.MODEL_FILENAME}' could not be found or downloaded, and no valid fallback .gguf files exist in '{config.MODELS_DIR}'."
    )
