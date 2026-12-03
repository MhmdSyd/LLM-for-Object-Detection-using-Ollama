"""Stamp Detector: FastAPI application (API + the single-page UI).

Run:  uvicorn app.main:app --port 8081     (or: python -m app)
"""
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .config import IMG_DIR, STATIC_DIR
from .db import init_db
from .routes import router

init_db()

app = FastAPI(title="Stamp Detector")
app.include_router(router)
app.mount("/images", StaticFiles(directory=IMG_DIR), name="images")  # rendered page images
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")  # UI css / js


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")
