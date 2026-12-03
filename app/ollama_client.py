"""Everything that talks to Ollama: streaming chat calls (all of them logged) and the model list."""
import base64
import json
import threading
import time
from pathlib import Path

import httpx

from .config import OLLAMA_URL
from .db import db, update_page
from .schemas import build_schema
from .state import CANCELLED, Cancelled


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
    timeout_s = int(run["page_timeout"] or 180)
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


def list_vision_models():
    """Installed Ollama models, vision-capable ones first. Raises ConnectionError if Ollama is down."""
    try:
        tags = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=10).json().get("models", [])
    except Exception as e:
        raise ConnectionError(f"Cannot reach Ollama at {OLLAMA_URL}: {e}") from e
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
