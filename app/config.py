"""Paths and limits. Everything can be moved with environment variables."""
import os
from pathlib import Path

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("STAMP_DATA_DIR", BASE_DIR / "data"))
IMG_DIR = DATA_DIR / "images"      # rendered pages:  images/<run>/page_<n>.png
UPLOAD_DIR = DATA_DIR / "uploads"  # original files:  uploads/<run>/<nnn>_<name>  (old runs: uploads/<run>.pdf)
DB_PATH = DATA_DIR / "history.db"
STATIC_DIR = Path(__file__).resolve().parent / "static"

for _d in (IMG_DIR, UPLOAD_DIR):
    _d.mkdir(parents=True, exist_ok=True)

ALLOWED_EXT = {".pdf", ".jpg", ".jpeg", ".png"}
MAX_IMAGE_SIDE = 4096  # bigger photos are scaled down (the models cannot use more anyway)
# hard cap on boxes per page in the JSON schema, so a model can't loop on endless boxes
MAX_DETECTIONS = {"stamp": 10, "general": 30}

# starting values of the settings (the UI loads them from GET /api/defaults)
DEFAULT_PARAMS = {"temperature": 0.0, "max_tokens": 2048, "page_timeout": 60, "dpi": 200, "coord_mode": "norm1000"}
