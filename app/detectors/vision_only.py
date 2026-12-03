"""Option 2, "Vision model only": the Ollama vision model returns the boxes (and optionally the text) itself.

Three attempts per page, each stricter about nothing and looser about format:
  1. JSON-schema constrained answer
  2. same, with a little temperature and a repeat penalty (breaks loops)
  3. free-form JSON (no schema)
A broken answer is not thrown away: complete boxes are recovered from it (`salvage`).
"""
import json

import httpx

from ..ollama_client import call_ollama, set_step
from ..schemas import normalize_result, render_prompt, salvage
from ..state import Cancelled


def run_page(run_id, page, run, img_path):
    """-> (result dict or None, raw model answer, error text or None)"""
    extract_text = bool(run["extract_text"])
    raw, result, err, fallback = None, None, None, None
    prompt = render_prompt(run["agent_prompt"], page["width"], page["height"], run["coord_mode"], extract_text)
    t = run["temperature"]
    attempts = [(t, 1.0, True), (max(t, 0.3), 1.1, True), (max(t, 0.2), 1.0, False)]
    for n, (temp, rep, fmt) in enumerate(attempts, start=1):
        tag = f"attempt {n}/{len(attempts)}"
        set_step(f"ai-only {tag}")
        try:
            raw, finish = call_ollama(run_id, page["id"], run, prompt, img_path, temp, rep, fmt)
            try:
                result = normalize_result(page["page_no"], json.loads(raw), extract_text)
                err = None
                break
            except (json.JSONDecodeError, AttributeError):
                why = {"length": "hit the max-token limit", "loop": "model got stuck in a loop",
                       "timeout": "page timeout"}.get(finish, "invalid JSON")
                err = f"{why}; {tag}"
                recovered = salvage(raw)  # keep complete boxes from the broken answer
                if recovered and fallback is None:
                    fallback = normalize_result(page["page_no"], recovered, extract_text)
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
