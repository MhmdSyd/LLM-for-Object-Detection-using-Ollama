"""
Stamp Detector - FastAPI + Ollama (vision) + SQLite

Two detection options:
  * Falcon + Gemma : Falcon Perception (GPU) or Gemma grounding finds the stamps; the boxes are shown
                     exactly as the detector returned them (no image processing, no edits).
  * Vision model   : the Ollama vision model returns the boxes itself ("AI only").

Input: one or more PDF / JPG / PNG files; together they form ONE run (every PDF page and every image
is one page of the run).

Run:
    pip install -r requirements.txt
    uvicorn main:app --port 8080
Open: http://127.0.0.1:8080
"""
import base64
import json
import os
import re
import shutil
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import fitz  # PyMuPDF - renders PDF pages to images (no poppler needed)
import httpx
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import falcon_detector as FD

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")

BASE = Path(__file__).parent
DATA = BASE / "data"
IMG_DIR = DATA / "images"      # rendered pages: images/<run>/page_<n>.png
UPLOAD_DIR = DATA / "uploads"  # original files: uploads/<run>/<nnn>_<name>  (old runs: uploads/<run>.pdf)
DB_PATH = DATA / "history.db"
for d in (IMG_DIR, UPLOAD_DIR):
    d.mkdir(parents=True, exist_ok=True)

ALLOWED_EXT = {".pdf", ".jpg", ".jpeg", ".png"}
MAX_IMAGE_SIDE = 4096  # bigger photos are scaled down (the models cannot use more anyway)

app = FastAPI(title="Stamp Detector")
app.mount("/images", StaticFiles(directory=IMG_DIR), name="images")

CANCELLED: set[int] = set()  # run ids the user asked to stop
MAX_STAMPS = 10  # hard cap in the JSON schema -> the model can't loop on endless boxes


class Cancelled(Exception):
    pass


# ----------------------------------------------------------------- database
@contextmanager
def db():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with db() as c:
        c.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT, model TEXT,
                system_prompt TEXT, agent_prompt TEXT,
                temperature REAL, extract_text INTEGER, dpi INTEGER,
                coord_mode TEXT, status TEXT, total_pages INTEGER DEFAULT 0,
                error TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE TABLE IF NOT EXISTS pages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER, page_no INTEGER,
                width INTEGER, height INTEGER,
                status TEXT, result_json TEXT, raw_response TEXT,
                error TEXT, seconds REAL
            );
            CREATE TABLE IF NOT EXISTS ai_calls (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER, page_id INTEGER, page_no INTEGER,
                step TEXT, model TEXT, temperature REAL, repeat_penalty REAL,
                used_schema INTEGER, num_predict INTEGER,
                system_prompt TEXT, user_prompt TEXT, image_chars INTEGER,
                response TEXT, finish_reason TEXT, error TEXT,
                seconds REAL, created_at TEXT DEFAULT CURRENT_TIMESTAMP
            );
            CREATE INDEX IF NOT EXISTS idx_ai_calls_run ON ai_calls(run_id, page_id);
            """
        )
        # migrations for databases created by older versions (old columns that are no longer used stay, harmless)
        cols = {r["name"] for r in c.execute("PRAGMA table_info(runs)")}
        for col, ddl in (("max_tokens", "INTEGER DEFAULT 2048"), ("page_timeout", "INTEGER DEFAULT 120"),
                         ("mode", "TEXT DEFAULT 'llm'"),  # old runs stay 'llm'
                         ("extra_json", "TEXT"), ("sources_json", "TEXT")):
            if col not in cols:
                c.execute(f"ALTER TABLE runs ADD COLUMN {col} {ddl}")
        pcols = {r["name"] for r in c.execute("PRAGMA table_info(pages)")}
        if "source" not in pcols:
            c.execute("ALTER TABLE pages ADD COLUMN source TEXT")
        # anything that was running when the server stopped can never finish
        c.execute("UPDATE runs SET status='error', error='Interrupted (server restarted)' "
                  "WHERE status IN ('pending','running')")
        c.execute("UPDATE pages SET status='error', error='Interrupted (server restarted)' "
                  "WHERE status IN ('pending','running')")


init_db()


def update_page(page_id: int, **fields):
    sets = ", ".join(f"{k}=?" for k in fields)
    with db() as c:
        c.execute(f"UPDATE pages SET {sets} WHERE id=?", (*fields.values(), page_id))


# ------------------------------------------------------------------- ollama
_CTX = threading.local()


def set_step(name: str):
    """Label for the AI calls that follow (stored in ai_calls.step)."""
    _CTX.step = name


def save_ai_call(run_id, page_id, run, user_prompt, temperature, repeat_penalty, use_format,
                 num_predict, image_chars, response, finish, error, seconds):
    """Store one complete AI exchange. Must never break the run, so errors are swallowed."""
    try:
        with db() as c:
            row = c.execute("SELECT page_no FROM pages WHERE id=?", (page_id,)).fetchone()
            c.execute(
                """INSERT INTO ai_calls (run_id,page_id,page_no,step,model,temperature,repeat_penalty,
                   used_schema,num_predict,system_prompt,user_prompt,image_chars,response,
                   finish_reason,error,seconds) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (run_id, page_id, row["page_no"] if row else None, getattr(_CTX, "step", ""),
                 run["model"], temperature, repeat_penalty, int(bool(use_format)), num_predict,
                 run["system_prompt"], user_prompt, image_chars, response, finish, error,
                 round(seconds, 2)))
    except Exception:
        pass


def build_schema(extract_text: bool, coord_mode: str) -> dict:
    """Flat schema: one small object per stamp. Coordinates come first so that a
    truncated answer still contains usable boxes. maxItems/maxLength stop endless lists."""
    num = {"type": "number"} if coord_mode == "norm1" else {"type": "integer"}
    props = {k: num for k in ("x1", "y1", "x2", "y2")}
    required = ["x1", "y1", "x2", "y2"]
    if extract_text:
        props["text"] = {"type": "string", "maxLength": 120}
        required.append("text")
    stamp = {"type": "object", "properties": props, "required": required}
    return {
        "type": "object",
        "properties": {
            "has_stamp": {"type": "boolean"},
            "stamps": {"type": "array", "items": stamp, "maxItems": MAX_STAMPS},
        },
        "required": ["has_stamp", "stamps"],
    }


COORD_HINTS = {
    "pixels": "absolute pixels of this image (origin top-left)",
    "norm1000": "coordinates normalized to a 0-1000 scale (origin top-left)",
    "norm1": "relative coordinates between 0 and 1 (origin top-left)",
}


def render_prompt(template: str, w: int, h: int, coord_mode: str, extract_text: bool) -> str:
    text_instr = (
        "For every stamp also read the text printed inside it and put it in the text field."
        if extract_text
        else "Do not extract any text."
    )
    text = (
        template.replace("{width}", str(w))
        .replace("{height}", str(h))
        .replace("{coord_hint}", COORD_HINTS.get(coord_mode, COORD_HINTS["pixels"]))
        .replace("{text_instruction}", text_instr)
    )
    # fixed output-format footer so custom prompts can't break the JSON contract
    fmt = (
        '{"has_stamp": true, "stamps": [{"x1": 0, "y1": 0, "x2": 0, "y2": 0'
        + (', "text": ""' if extract_text else "")
        + "}]}"
    )
    return (
        text
        + "\n\nReply with compact JSON only, in exactly this shape: " + fmt
        + f"\n(x1,y1) = top-left corner, (x2,y2) = bottom-right corner. List every stamp ONCE, at most {MAX_STAMPS}. "
        'If there is no stamp reply {"has_stamp": false, "stamps": []}.'
    )


def call_ollama(run_id, page_id, run, user_prompt, image_path, temperature, repeat_penalty,
                use_format=True, think=False, image_b64=None, schema=None, num_predict=None,
                raw_prefix=""):
    """Runs one AI call and saves the complete exchange in the ai_calls table."""
    t0, raw, finish, err = time.time(), None, None, None
    try:
        raw, finish = _call_ollama_inner(run_id, page_id, run, user_prompt, image_path, temperature,
                                         repeat_penalty, use_format, think, image_b64, schema,
                                         num_predict, raw_prefix)
        return raw, finish
    except BaseException as e:  # includes Cancelled / timeouts: the attempt is still worth keeping
        err = f"{type(e).__name__}: {e}"
        raise
    finally:
        save_ai_call(run_id, page_id, run, user_prompt, temperature, repeat_penalty, use_format,
                     int(num_predict or run["max_tokens"] or 2048),
                     len(image_b64) if image_b64 else (Path(image_path).stat().st_size if image_path else 0),
                     raw, finish, err, time.time() - t0)


def _call_ollama_inner(run_id, page_id, run, user_prompt, image_path, temperature, repeat_penalty,
                       use_format=True, think=False, image_b64=None, schema=None, num_predict=None,
                       raw_prefix=""):
    """Streams the answer so we can (a) show live progress and (b) stop a runaway
    generation: token cap, timeout, user cancel, or detected repetition loop.
    Returns (raw_text, finish_reason) where finish_reason is 'stop', 'length' or 'loop'."""
    extract_text = bool(run["extract_text"])
    timeout_s = int(run["page_timeout"] or 120)
    b64 = image_b64 or base64.b64encode(Path(image_path).read_bytes()).decode()
    payload = {
        "model": run["model"],
        "stream": True,
        "keep_alive": "10m",
        "options": {
            "temperature": temperature,
            "num_predict": int(num_predict or run["max_tokens"] or 2048),  # hard cap on generated tokens
            "repeat_penalty": repeat_penalty,
        },
        "messages": [
            {"role": "system", "content": run["system_prompt"]},
            {"role": "user", "content": user_prompt, "images": [b64]},
        ],
    }
    if use_format:
        payload["format"] = schema or build_schema(extract_text, run["coord_mode"])
    if not think:
        payload["think"] = False  # thinking tokens would eat the token budget
    parts: list[str] = []
    finish = None
    started = last_flush = time.time()
    timeout = httpx.Timeout(connect=10, write=60, pool=10, read=timeout_s)
    try:
        with httpx.stream("POST", f"{OLLAMA_URL}/api/chat", json=payload, timeout=timeout) as r:
            if r.status_code >= 400:
                r.read()
                body = r.text[:500]
                if "think" in body.lower() and not think:  # model has no thinking support
                    return _call_ollama_inner(run_id, page_id, run, user_prompt, image_path,
                                              temperature, repeat_penalty, use_format, think=True,
                                              image_b64=image_b64, schema=schema,
                                              num_predict=num_predict, raw_prefix=raw_prefix)
                raise RuntimeError(f"Ollama HTTP {r.status_code}: {body}")
            for line in r.iter_lines():
                if run_id in CANCELLED:
                    raise Cancelled()
                if time.time() - started > timeout_s:
                    finish = "timeout"
                    break
                if not line:
                    continue
                chunk = json.loads(line)
                if chunk.get("error"):
                    raise RuntimeError(chunk["error"])
                parts.append((chunk.get("message") or {}).get("content", ""))
                if time.time() - last_flush > 1:  # live progress + loop detection
                    text = "".join(parts)
                    update_page(page_id, raw_response=raw_prefix + text)
                    last_flush = time.time()
                    if len(text) > 400 and text[:-80].count(text[-80:]) >= 3:
                        finish = "loop"
                        break
                if chunk.get("done"):
                    finish = chunk.get("done_reason")
                    break
    except httpx.ReadTimeout:
        finish = "timeout"
    raw = "".join(parts)
    update_page(page_id, raw_response=raw_prefix + raw)
    return raw, finish


def _n(v):
    f = float(v)
    return int(f) if f.is_integer() else round(f, 4)


def _box(s):
    """stamp object {x1,y1,x2,y2} (or legacy [[x1,y1],[x2,y2]]) -> [[x1,y1],[x2,y2]] or None"""
    try:
        if isinstance(s, dict):
            return [[_n(s["x1"]), _n(s["y1"])], [_n(s["x2"]), _n(s["y2"])]]
        if isinstance(s, (list, tuple)) and len(s) == 2:
            return [[_n(s[0][0]), _n(s[0][1])], [_n(s[1][0]), _n(s[1][1])]]
    except (KeyError, TypeError, ValueError, IndexError):
        pass
    return None


def normalize_result(page_no: int, parsed: dict, extract_text: bool) -> dict:
    items = parsed.get("stamps")
    if items is None:  # legacy shape
        items = parsed.get("stamp_location") or []
        legacy_texts = parsed.get("stamp_text") or []
        items = [(b, legacy_texts[i] if i < len(legacy_texts) else "") for i, b in enumerate(items)]
    else:
        items = [(s, s.get("text", "") if isinstance(s, dict) else "") for s in items]
    locs, texts, seen = [], [], set()
    for s, t in items:
        b = _box(s)
        if not b or b[0] == b[1] or b[0][0] == b[1][0] or b[0][1] == b[1][1]:
            continue  # unreadable or zero-area box
        key = json.dumps(b)
        if key in seen:
            continue  # model repeated the same box
        seen.add(key)
        locs.append(b)
        texts.append(str(t))
    has = bool(parsed.get("has_stamp")) or bool(locs)
    out = {"page": page_no, "has_stamp": has, "stamp_location": locs}
    if extract_text:
        out["stamp_text"] = texts
    return out


def salvage(raw: str):
    """Recover every COMPLETE stamp object from a truncated / looping answer."""
    stamps = []
    for m in re.finditer(r"\{[^{}]*\}", raw or ""):
        try:
            d = json.loads(m.group(0))
        except json.JSONDecodeError:
            continue
        if isinstance(d, dict) and all(k in d for k in ("x1", "y1", "x2", "y2")):
            stamps.append(d)
    return {"has_stamp": True, "stamps": stamps} if stamps else None


# ------------------------------------------------ Falcon + Gemma mode
# The detector (Falcon Perception on an NVIDIA GPU, or Gemma grounding through Ollama) finds the stamps
# and its boxes are shown EXACTLY as returned: no image processing, no outline measuring, no AI
# re-checking, no merging. Only the unit conversion needed to draw them (Gemma's 0-1000 -> pixels).
GROUND_PROMPT = """Detect every instance of: "{q}".
Return ONLY a JSON list inside a ```json block. Each item must be {"box_2d": [y_min, x_min, y_max, x_max], "label": "<short name>"} with coordinates normalized to 0-1000. Give each instance its own tight box. If nothing matches, return []. Limit to 40 items."""

PROMPT_DEFAULTS = {"ground": GROUND_PROMPT, "falcon_query": "stamp"}  # served to the UI by /api/prompt-defaults
EXTRA_KEYS = {"ground_prompt", "falcon_query", "falcon_backend"}


def ground_prompt_for(run, query):
    tpl = ((run.get("extra") or {}).get("ground_prompt") or "").strip() or GROUND_PROMPT
    prompt = tpl.replace("{q}", query)
    if "{q}" not in tpl:  # the user's prompt has no placeholder: still tell the model what to find
        prompt += f'\nObject to find: "{query}"'
    return prompt


def detect_gemma(run_id, p, run, img_path, query, get_log):
    """Gemma 4 grounding through Ollama -> [{'bbox': [x1,y1,x2,y2]}] in page pixels."""
    W, H = p["width"], p["height"]
    set_step(f"gemma grounding '{query}'")
    raw, _ = call_ollama(run_id, p["id"], run, ground_prompt_for(run, query), img_path, 0.0, 1.0, False,
                         num_predict=1500, raw_prefix=get_log())
    dets = []
    for y1, x1, y2, x2 in FD.parse_boxes(raw):
        x1, x2 = sorted((x1, x2))
        y1, y2 = sorted((y1, y2))
        bbox = [max(0, int(x1 / 1000 * W)), max(0, int(y1 / 1000 * H)),
                min(W, int(x2 / 1000 * W)), min(H, int(y2 / 1000 * H))]
        if bbox[2] - bbox[0] >= 3 and bbox[3] - bbox[1] >= 3:
            dets.append({"bbox": bbox})
    return dets


def falcon_page(run_id, p, run, img_path):
    """One page in Falcon + Gemma mode -> (result, log). Honors the run's backend: auto | falcon | gemma."""
    log = ""

    def L(msg):
        nonlocal log
        log += msg + "\n"
        update_page(p["id"], raw_response=log)

    ex = run.get("extra") or {}
    pref = ex.get("falcon_backend") or "auto"
    queries = [q.strip() for q in re.split(r"[,;\n]", ex.get("falcon_query") or "stamp") if q.strip()] or ["stamp"]
    use_falcon = pref in ("auto", "falcon")
    if use_falcon:
        try:
            FD.ensure_falcon()
        except Exception as e:
            if pref == "falcon":
                raise RuntimeError(f"Falcon is not available: {e}")
            L(f"Falcon unavailable ({e}) -> using Gemma grounding")
            use_falcon = False
    found, used = [], []  # found: (bbox, query, backend)
    for q in queries:
        if run_id in CANCELLED:
            raise Cancelled()
        dets, backend = None, None
        if use_falcon:
            try:
                dets, backend = FD.detect_falcon(img_path, q), "falcon"
            except Cancelled:
                raise
            except Exception as e:
                if pref == "falcon":
                    raise RuntimeError(f"Falcon failed: {e}")
                L(f"Falcon failed ({e}) -> using Gemma grounding")
                use_falcon = False
        if dets is None:
            dets, backend = detect_gemma(run_id, p, run, img_path, q, lambda: log), "gemma"
        L(f"{backend} '{q}': {len(dets)} detection(s)")
        used.append(backend)
        found += [(d["bbox"], q, backend) for d in dets]
    result = {
        "page": p["page_no"], "has_stamp": bool(found), "method": "falcon",
        "detector": {"backend": "+".join(sorted(set(used))), "queries": queries, "detections": len(found)},
        "stamp_location": [[[b[0], b[1]], [b[2], b[3]]] for b, _, _ in found],
        "stamp_polygon": [[[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]] for b, _, _ in found],
        "stamp_query": [q for _, q, _ in found],
        "stamp_backend": [be for _, _, be in found],
    }
    return result, log



# --------------------------------------------------------------- processing
def render_sources(run_id, run, sources, out_dir):
    """PDFs and images -> page_<n>.png + one `pages` row each. Returns the number of pages."""
    from PIL import Image  # Pillow: reads jpg/png (also needed by Falcon)
    n = 0
    for s in sources:
        path, name = UPLOAD_DIR / str(run_id) / s["file"], s["name"]
        try:
            if name.lower().endswith(".pdf"):
                doc = fitz.open(path)
                for i, page in enumerate(doc, start=1):
                    n += 1
                    pix = page.get_pixmap(dpi=run["dpi"])
                    pix.save(out_dir / f"page_{n}.png")
                    add_page(run_id, n, pix.width, pix.height, f"{name} p.{i}")
                doc.close()
            else:
                from PIL import ImageOps
                im = ImageOps.exif_transpose(Image.open(path)).convert("RGBA")  # phone photos: honor rotation
                bg = Image.new("RGB", im.size, (255, 255, 255))                  # transparent PNG -> white, not black
                bg.paste(im, mask=im.getchannel("A"))
                bg.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
                n += 1
                bg.save(out_dir / f"page_{n}.png")
                add_page(run_id, n, bg.width, bg.height, name)
        except Exception as e:
            raise RuntimeError(f"Cannot read '{name}': {e}")
    return n


def add_page(run_id, n, w, h, source):
    with db() as c:
        c.execute("INSERT INTO pages (run_id,page_no,width,height,status,source) VALUES (?,?,?,?,'pending',?)",
                  (run_id, n, w, h, source))


def process_run(run_id: int):
    with db() as c:
        run = dict(c.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone())
    try:  # detector options / prompt edited in the UI (see create_run)
        run["extra"] = json.loads(run.get("extra_json") or "{}")
    except json.JSONDecodeError:
        run["extra"] = {}
    sources = json.loads(run.get("sources_json") or "[]")
    out_dir = IMG_DIR / str(run_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    extract_text = bool(run["extract_text"])

    try:
        # 1) files -> page images (every PDF page and every image is one page of this run)
        total = 0
        for s in sources:  # count first so the progress bar knows the total
            if s["name"].lower().endswith(".pdf"):
                try:
                    with fitz.open(UPLOAD_DIR / str(run_id) / s["file"]) as d:
                        total += len(d)
                except Exception as e:
                    raise RuntimeError(f"Cannot read '{s['name']}': {e}")
            else:
                total += 1
        with db() as c:
            c.execute("UPDATE runs SET total_pages=?, status='running' WHERE id=?", (total, run_id))
        render_sources(run_id, run, sources, out_dir)

        # 2) loop over pages -> detect stamps
        with db() as c:
            pages = [dict(r) for r in c.execute(
                "SELECT * FROM pages WHERE run_id=? ORDER BY page_no", (run_id,))]
        for p in pages:
            if run_id in CANCELLED:
                raise Cancelled()
            t0 = time.time()
            img_path = out_dir / f"page_{p['page_no']}.png"
            update_page(p["id"], status="running", raw_response="", error=None)
            if run.get("mode") == "falcon":
                result, raw, err = None, None, None
                try:
                    result, raw = falcon_page(run_id, p, run, img_path)
                except Cancelled:
                    raise
                except Exception as e:
                    err = f"{type(e).__name__}: {e}"
                update_page(
                    p["id"], status="error" if result is None else "done",
                    result_json=json.dumps(result) if result else None,
                    raw_response=raw, error=err, seconds=round(time.time() - t0, 2),
                )
                continue
            raw, result, err, fallback = None, None, None, None
            prompt = render_prompt(run["agent_prompt"], p["width"], p["height"],
                                   run["coord_mode"], extract_text)
            t = run["temperature"]
            # 1) schema-constrained  2) + temperature/repeat penalty  3) free-form JSON (no schema)
            attempts = [(t, 1.0, True), (max(t, 0.3), 1.1, True), (max(t, 0.2), 1.0, False)]
            for n, (temp, rep, fmt) in enumerate(attempts, start=1):
                tag = f"attempt {n}/{len(attempts)}"
                set_step(f"ai-only {tag}")
                try:
                    raw, finish = call_ollama(run_id, p["id"], run, prompt, img_path, temp, rep, fmt)
                    try:
                        result = normalize_result(p["page_no"], json.loads(raw), extract_text)
                        err = None
                        break
                    except (json.JSONDecodeError, AttributeError):
                        why = {"length": "hit the max-token limit", "loop": "model got stuck in a loop",
                               "timeout": "page timeout"}.get(finish, "invalid JSON")
                        err = f"{why}; {tag}"
                        rec = salvage(raw)  # keep complete boxes from the broken answer
                        if rec and fallback is None:
                            fallback = normalize_result(p["page_no"], rec, extract_text)
                            fallback["warning"] = f"partial result recovered ({why})"
                except Cancelled:
                    raise
                except Exception as e:
                    err = f"{type(e).__name__}: {e}; {tag}"
                    if isinstance(e, httpx.ConnectError):
                        break  # Ollama is down, retrying won't help
            if result is None and fallback is not None:
                result, err = fallback, None
            update_page(
                p["id"],
                status="error" if result is None else "done",
                result_json=json.dumps(result) if result else None,
                raw_response=raw, error=err if result is None else None,
                seconds=round(time.time() - t0, 2),
            )
        with db() as c:
            c.execute("UPDATE runs SET status='done' WHERE id=?", (run_id,))
    except Cancelled:
        with db() as c:
            c.execute("UPDATE pages SET status='error', error='Stopped by user' "
                      "WHERE run_id=? AND status IN ('pending','running')", (run_id,))
            c.execute("UPDATE runs SET status='cancelled', error='Stopped by user' WHERE id=?", (run_id,))
    except Exception as e:
        with db() as c:
            c.execute("UPDATE runs SET status='error', error=? WHERE id=?", (str(e), run_id))
    finally:
        CANCELLED.discard(run_id)


# --------------------------------------------------------------------- API
@app.get("/")
def index():
    return FileResponse(BASE / "index.html")


@app.get("/api/prompt-defaults")
def prompt_defaults():
    """Built-in prompts, so the UI does not need its own copy of them."""
    return PROMPT_DEFAULTS


@app.post("/api/falcon/check")
def falcon_check():
    """Try to load Falcon Perception (slow the first time) and report why it can or cannot run."""
    return FD.status(load=True)


@app.get("/api/models")
def list_models():
    try:
        tags = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=10).json().get("models", [])
    except Exception as e:
        raise HTTPException(502, f"Cannot reach Ollama at {OLLAMA_URL}: {e}")
    models = []
    for m in tags:
        name = m["name"]
        vision = False
        try:  # newer Ollama versions expose capabilities
            info = httpx.post(f"{OLLAMA_URL}/api/show", json={"model": name}, timeout=10).json()
            vision = "vision" in (info.get("capabilities") or [])
        except Exception:
            pass
        models.append({"name": name, "vision": vision})
    models.sort(key=lambda m: (not m["vision"], m["name"]))
    return models


@app.post("/api/runs")
async def create_run(
    background: BackgroundTasks,
    files: list[UploadFile] = File(...),
    model: str = Form(...),
    system_prompt: str = Form(...),
    agent_prompt: str = Form(...),
    temperature: float = Form(0.0),
    extract_text: bool = Form(False),
    dpi: int = Form(150),
    coord_mode: str = Form("norm1000"),
    max_tokens: int = Form(2048),
    page_timeout: int = Form(120),
    mode: str = Form("falcon"),
    extra_json: str = Form(""),
):
    """One run from one or more files: PDFs (every page) and JPG / PNG images (one page each)."""
    if not files:
        raise HTTPException(400, "Choose at least one PDF, JPG or PNG file")
    for f in files:
        if Path(f.filename or "").suffix.lower() not in ALLOWED_EXT:
            raise HTTPException(400, f"'{f.filename}' is not supported. Upload PDF, JPG or PNG files.")
    if mode not in ("falcon", "llm"):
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
            (", ".join(names), model, system_prompt, agent_prompt, temperature,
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


@app.post("/api/runs/{run_id}/cancel")
def cancel_run(run_id: int):
    CANCELLED.add(run_id)
    return {"ok": True}


@app.get("/api/runs")
def list_runs():
    with db() as c:
        rows = c.execute(
            """SELECT r.id, r.filename, r.model, r.mode, r.status, r.total_pages, r.created_at,
                      (SELECT COUNT(*) FROM pages p WHERE p.run_id=r.id AND p.status IN ('done','error')) AS processed
               FROM runs r ORDER BY r.id DESC LIMIT 100"""
        ).fetchall()
    return [dict(r) for r in rows]


@app.get("/api/runs/{run_id}")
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


@app.get("/api/runs/{run_id}/ai_calls")
def get_ai_calls(run_id: int, page: int | None = None):
    """Every AI call of a run (optionally one page): prompt, complete response, timing."""
    q, args = "SELECT * FROM ai_calls WHERE run_id=?", [run_id]
    if page is not None:
        q, args = q + " AND page_no=?", args + [page]
    with db() as c:
        rows = c.execute(q + " ORDER BY id", args).fetchall()
    return [dict(r) for r in rows]


@app.delete("/api/runs/{run_id}")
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
