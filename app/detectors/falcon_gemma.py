"""Option 1, "Falcon + Gemma": a detector finds the stamps and its boxes are shown exactly as returned.

Backends (run setting `falcon_backend`):
  auto   - Falcon Perception if it can load (NVIDIA GPU), otherwise Gemma grounding
  falcon - Falcon only; an error if it cannot run
  gemma  - Gemma grounding only

No image processing happens afterwards: no outline measuring, no trimming, no re-checking, no merging.
"""
import re

from ..db import update_page
from ..state import CANCELLED, Cancelled
from . import falcon
from .gemma_grounding import detect_gemma


def run_page(run_id, page, run, img_path):
    """-> (result dict or None, log text, error text or None)"""
    log = ""

    def say(msg):
        nonlocal log
        log += msg + "\n"
        update_page(page["id"], raw_response=log)

    extra = run.get("extra") or {}
    pref = extra.get("falcon_backend") or "auto"
    queries = [q.strip() for q in re.split(r"[,;\n]", extra.get("falcon_query") or "stamp") if q.strip()] or ["stamp"]
    found, used = [], []  # found: (bbox, query, backend)
    try:
        use_falcon = pref in ("auto", "falcon")
        if use_falcon:
            try:
                falcon.ensure_falcon()
            except Exception as e:
                if pref == "falcon":
                    raise RuntimeError(f"Falcon is not available: {e}")
                say(f"Falcon unavailable ({e}) -> using Gemma grounding")
                use_falcon = False
        for q in queries:
            if run_id in CANCELLED:
                raise Cancelled()
            dets, backend = None, None
            if use_falcon:
                try:
                    dets, backend = falcon.detect_falcon(img_path, q), "falcon"
                except Cancelled:
                    raise
                except Exception as e:
                    if pref == "falcon":
                        raise RuntimeError(f"Falcon failed: {e}")
                    say(f"Falcon failed ({e}) -> using Gemma grounding")
                    use_falcon = False
            if dets is None:
                dets, backend = detect_gemma(run_id, page, run, img_path, q, lambda: log), "gemma"
            say(f"{backend} '{q}': {len(dets)} detection(s)")
            used.append(backend)
            found += [(d["bbox"], q, backend) for d in dets]
    except Cancelled:
        raise
    except Exception as e:
        return None, log, f"{type(e).__name__}: {e}"
    result = {
        "page": page["page_no"], "has_stamp": bool(found), "method": "falcon",
        "detector": {"backend": "+".join(sorted(set(used))), "queries": queries, "detections": len(found)},
        "stamp_location": [[[b[0], b[1]], [b[2], b[3]]] for b, _, _ in found],
        "stamp_polygon": [[[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]] for b, _, _ in found],
        "stamp_query": [q for _, q, _ in found],
        "stamp_backend": [be for _, _, be in found],
    }
    return result, log, None
