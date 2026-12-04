"""REST API. See docs/api.md."""
import json
import re
import shutil
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, UploadFile

from . import ollama_client
from .config import ALLOWED_EXT, DEFAULT_PARAMS, IMG_DIR, UPLOAD_DIR
from .db import db
from .pipeline import process_run
from .prompts import MODES
from .state import CANCELLED

router = APIRouter(prefix="/api")


@router.get("/defaults")
def defaults():
    """Everything the UI needs to start with: both options (label and built-in prompts) and the starting settings."""
    return {"modes": MODES, "params": DEFAULT_PARAMS}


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
    mode: str = Form("stamp"),
    query: str = Form(""),
    system_prompt: str = Form(""),
    agent_prompt: str = Form(""),
    temperature: float = Form(DEFAULT_PARAMS["temperature"]),
    extract_text: bool = Form(False),
    dpi: int = Form(DEFAULT_PARAMS["dpi"]),
    coord_mode: str = Form(DEFAULT_PARAMS["coord_mode"]),
    max_tokens: int = Form(DEFAULT_PARAMS["max_tokens"]),
    page_timeout: int = Form(DEFAULT_PARAMS["page_timeout"]),
):
    """One run from one or more files: PDFs (every page) and JPG / PNG images (one page each)."""
    if not files:
        raise HTTPException(400, "Choose at least one PDF, JPG or PNG file")
    for f in files:
        if Path(f.filename or "").suffix.lower() not in ALLOWED_EXT:
            raise HTTPException(400, f"'{f.filename}' is not supported. Upload PDF, JPG or PNG files.")
    if mode not in MODES:
        raise HTTPException(400, f"mode must be one of: {', '.join(MODES)}")
    query = query.strip()
    if mode == "general" and not query:
        raise HTTPException(400, "General object detection needs something to find, for example: person, red car")
    names = [Path(f.filename).name for f in files]
    with db() as c:
        cur = c.execute(
            """INSERT INTO runs (filename,model,mode,query,system_prompt,agent_prompt,temperature,
               extract_text,dpi,coord_mode,max_tokens,page_timeout,status)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,'pending')""",
            (", ".join(names), model, mode, query if mode == "general" else None,
             system_prompt.strip() or MODES[mode]["system"], agent_prompt.strip() or MODES[mode]["agent"],
             temperature, int(extract_text and mode == "stamp"), dpi, coord_mode, max_tokens, page_timeout),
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
            """SELECT r.id, r.filename, r.model, r.mode, r.query, r.status, r.total_pages, r.created_at,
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
    """Every model call of a run (optionally one page): prompts, complete response, timing."""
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
