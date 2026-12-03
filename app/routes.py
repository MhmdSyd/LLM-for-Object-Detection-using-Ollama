"""REST API. See docs/api.md."""
import json
import re
import shutil
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, UploadFile

from . import ollama_client
from .config import ALLOWED_EXT, IMG_DIR, UPLOAD_DIR
from .db import db
from .detectors import falcon
from .pipeline import process_run
from .prompts import DEFAULT_SYSTEM, DEFAULT_AGENT, PROMPT_DEFAULTS
from .state import CANCELLED

router = APIRouter(prefix="/api")

# options of "Falcon + Gemma" that the UI sends as one JSON object (stored with the run)
EXTRA_KEYS = {"ground_prompt", "falcon_query", "falcon_backend"}
MODES = ("falcon", "llm")


@router.get("/prompt-defaults")
def prompt_defaults():
    """Built-in prompts, so the UI does not need its own copy of them."""
    return PROMPT_DEFAULTS


@router.post("/falcon/check")
def falcon_check():
    """Try to load Falcon Perception (slow the first time) and report why it can or cannot run."""
    return falcon.status(load=True)


@router.get("/models")
def list_models():
    try:
        return ollama_client.list_vision_models()
    except ConnectionError as e:
        raise HTTPException(502, str(e))


@router.post("/runs")
async def create_run(
    background: BackgroundTasks,
    files: list[UploadFile] = File(...),
    model: str = Form(...),
    system_prompt: str = Form(""),
    agent_prompt: str = Form(""),
    temperature: float = Form(0.0),
    extract_text: bool = Form(False),
    dpi: int = Form(200),
    coord_mode: str = Form("norm1000"),
    max_tokens: int = Form(2048),
    page_timeout: int = Form(60),
    mode: str = Form("falcon"),
    extra_json: str = Form(""),
):
    """One run from one or more files: PDFs (every page) and JPG / PNG images (one page each)."""
    if not files:
        raise HTTPException(400, "Choose at least one PDF, JPG or PNG file")
    for f in files:
        if Path(f.filename or "").suffix.lower() not in ALLOWED_EXT:
            raise HTTPException(400, f"'{f.filename}' is not supported. Upload PDF, JPG or PNG files.")
    if mode not in MODES:
        raise HTTPException(400, "mode must be 'falcon' or 'llm'")
    try:
        raw_extra = json.loads(extra_json) if extra_json.strip() else {}
    except json.JSONDecodeError:
        raise HTTPException(400, "extra_json is not valid JSON")
    extra = {k: str(v).strip() for k, v in (raw_extra or {}).items() if k in EXTRA_KEYS and str(v).strip()}
    if extra.get("falcon_backend") not in (None, "auto", "falcon", "gemma"):
        extra.pop("falcon_backend")
    if mode == "falcon":
        coord_mode = "pixels"  # Falcon / Gemma boxes are stored in page pixels
    names = [Path(f.filename).name for f in files]
    with db() as c:
        cur = c.execute(
            """INSERT INTO runs (filename,model,system_prompt,agent_prompt,temperature,
               extract_text,dpi,coord_mode,max_tokens,page_timeout,mode,extra_json,status)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,'pending')""",
            (", ".join(names), model, system_prompt.strip() or DEFAULT_SYSTEM,
             agent_prompt.strip() or DEFAULT_AGENT, temperature,
             int(extract_text and mode == "llm"), dpi, coord_mode, max_tokens, page_timeout,
             mode, json.dumps(extra)),
        )
        run_id = cur.lastrowid
    up_dir = UPLOAD_DIR / str(run_id)
    up_dir.mkdir(parents=True, exist_ok=True)
    sources = []
    for i, (f, name) in enumerate(zip(files, names), start=1):
        saved = f"{i:03d}_{re.sub(r'[^A-Za-z0-9._-]+', '_', name)}"
        with open(up_dir / saved, "wb") as out:
            shutil.copyfileobj(f.file, out)
        sources.append({"file": saved, "name": name})
    with db() as c:
        c.execute("UPDATE runs SET sources_json=? WHERE id=?", (json.dumps(sources), run_id))
    background.add_task(process_run, run_id)
    return {"run_id": run_id}


@router.post("/runs/{run_id}/cancel")
def cancel_run(run_id: int):
    CANCELLED.add(run_id)
    return {"ok": True}


@router.get("/runs")
def list_runs():
    with db() as c:
        rows = c.execute(
            """SELECT r.id, r.filename, r.model, r.mode, r.status, r.total_pages, r.created_at,
                      (SELECT COUNT(*) FROM pages p WHERE p.run_id=r.id AND p.status IN ('done','error')) AS processed
               FROM runs r ORDER BY r.id DESC LIMIT 100"""
        ).fetchall()
    return [dict(r) for r in rows]


@router.get("/runs/{run_id}")
def get_run(run_id: int):
    with db() as c:
        run = c.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        if not run:
            raise HTTPException(404, "Run not found")
        pages = c.execute("SELECT * FROM pages WHERE run_id=? ORDER BY page_no", (run_id,)).fetchall()
    out = dict(run)
    out["pages"] = [
        {
            "page_no": p["page_no"], "width": p["width"], "height": p["height"], "source": p["source"],
            "status": p["status"], "error": p["error"], "seconds": p["seconds"],
            "raw_response": p["raw_response"],
            "result": json.loads(p["result_json"]) if p["result_json"] else None,
            "image_url": f"/images/{run_id}/page_{p['page_no']}.png",
        }
        for p in pages
    ]
    return out


@router.get("/runs/{run_id}/ai_calls")
def get_ai_calls(run_id: int, page: int | None = None):
    """Every AI call of a run (optionally one page): prompt, complete response, timing."""
    q, args = "SELECT * FROM ai_calls WHERE run_id=?", [run_id]
    if page is not None:
        q, args = q + " AND page_no=?", args + [page]
    with db() as c:
        rows = c.execute(q + " ORDER BY id", args).fetchall()
    return [dict(r) for r in rows]


@router.delete("/runs/{run_id}")
def delete_run(run_id: int):
    CANCELLED.add(run_id)  # stop it if still running
    with db() as c:
        c.execute("DELETE FROM ai_calls WHERE run_id=?", (run_id,))
        c.execute("DELETE FROM pages WHERE run_id=?", (run_id,))
        c.execute("DELETE FROM runs WHERE id=?", (run_id,))
    shutil.rmtree(IMG_DIR / str(run_id), ignore_errors=True)
    shutil.rmtree(UPLOAD_DIR / str(run_id), ignore_errors=True)
    (UPLOAD_DIR / f"{run_id}.pdf").unlink(missing_ok=True)  # runs made by older versions
    return {"ok": True}
