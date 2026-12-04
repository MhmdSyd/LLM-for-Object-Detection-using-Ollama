"""The detector: send one page to the Ollama vision model and read the boxes from its answer.

Both options (stamp and general object detection) use this one code path; they differ only by the
prompt, the schema and the label on each box (see prompts.py / schemas.py).

Three attempts per page, each looser about format:
  1. JSON-schema constrained answer
  2. same, with a little temperature and a repeat penalty (breaks loops)
  3. free-form JSON (no schema)
A broken answer is not thrown away: complete boxes are recovered from it (`salvage`).
"""
import json

import httpx

from .ollama_client import call_ollama, set_step
from .schemas import WIRE, build_schema, normalize_result, render_prompt, salvage
from .state import Cancelled


def run_page(run_id, page, run, img_path):
    """-> (result dict or None, raw model answer, error text or None)"""
    mode = run.get("mode") if run.get("mode") in WIRE else "stamp"
    extract_text = bool(run["extract_text"]) and mode == "stamp"
    prompt = render_prompt(run["agent_prompt"], page["width"], page["height"], run["coord_mode"],
                           mode, extract_text, run.get("query") or "")
    schema = build_schema(mode, extract_text, run["coord_mode"])
    t = run["temperature"]
    attempts = [(t, 1.0, True), (max(t, 0.3), 1.1, True), (max(t, 0.2), 1.0, False)]
    raw, result, err, fallback = None, None, None, None
    for n, (temp, rep, use_schema) in enumerate(attempts, start=1):
        tag = f"attempt {n}/{len(attempts)}"
        set_step(f"{mode} {tag}")
        try:
            raw, finish = call_ollama(run_id, page["id"], run, prompt, img_path, temp, rep, use_schema, schema=schema)
            try:
                result = normalize_result(page["page_no"], json.loads(raw), mode, extract_text)
                err = None
                break
            except (json.JSONDecodeError, AttributeError):
                why = {"length": "hit the max-token limit", "loop": "model got stuck in a loop",
                       "timeout": "page timeout"}.get(finish, "invalid JSON")
                err = f"{why}; {tag}"
                recovered = salvage(raw, mode)  # keep complete boxes from the broken answer
                if recovered and fallback is None:
                    fallback = normalize_result(page["page_no"], recovered, mode, extract_text)
                    fallback["warning"] = f"partial result recovered ({why})"
        except Cancelled:
            raise
        except Exception as e:
            err = f"{type(e).__name__}: {e}; {tag}"
            if isinstance(e, httpx.ConnectError):
                break  # Ollama is down, retrying won't help
    if result is None and fallback is not None:
        result, err = fallback, None
    return result, raw, (err if result is None else None)
