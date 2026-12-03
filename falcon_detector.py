"""Falcon Perception detector + Gemma box parsing (ported from agent_studio.py).

Falcon Perception runs through PyTorch (NVIDIA GPU), NOT through Ollama. Everything heavy
(torch, transformers, PIL) is imported lazily, so the app starts and works without them; they are
only needed for the "Falcon + Gemma" mode when the Falcon backend is used.

The detections are returned exactly as Falcon / Gemma give them (boxes in image pixels). No image
processing is applied to them.

Environment variables (same names as in agent_studio.py):
  FALCON_ID        default tiiuae/Falcon-Perception
  FALCON_REVISION  e.g. 19-08-2026 for the RL post-trained (denser scenes) version
  FALCON_COMPILE   1/0 -> torch.compile (default 0 on Windows, 1 elsewhere)
"""
import importlib.util
import json
import logging
import os
import re
import threading

log = logging.getLogger("stamp-falcon")

FALCON_ID = os.environ.get("FALCON_ID", "tiiuae/Falcon-Perception")
FALCON_REVISION = os.environ.get("FALCON_REVISION", "") or None
FALCON_COMPILE = os.environ.get("FALCON_COMPILE", "0" if os.name == "nt" else "1") == "1"

_lock = threading.RLock()  # one GPU job at a time; also protects loading
_falcon = None
_load_error = None   # why loading failed
_infer_error = None  # why inference failed (e.g. FlexAttention / Triton problems on Windows)


def status(load=False):
    """What the UI shows. load=True really tries to load the model (slow the first time)."""
    if load:
        try:
            ensure_falcon(retry=True)
        except Exception:  # noqa: BLE001 - the reason is reported below
            pass
    return {
        "torch_installed": importlib.util.find_spec("torch") is not None,
        "transformers_installed": importlib.util.find_spec("transformers") is not None,
        "loaded": _falcon is not None and not _infer_error,
        "error": _infer_error or _load_error,
        "model": FALCON_ID + (f"@{FALCON_REVISION}" if FALCON_REVISION else ""),
    }


def ensure_falcon(retry=False):
    """Load Falcon once. Raises RuntimeError with the reason if it cannot run."""
    global _falcon, _load_error, _infer_error
    with _lock:
        if retry:
            _load_error = _infer_error = None
        if _infer_error:
            raise RuntimeError(_infer_error)
        if _falcon is not None:
            return
        if _load_error:
            raise RuntimeError(_load_error)
        try:
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("PyTorch cannot see a CUDA GPU")
            from transformers import AutoModelForCausalLM
            kw = dict(trust_remote_code=True, device_map={"": "cuda:0"})
            if FALCON_REVISION:
                kw["revision"] = FALCON_REVISION
            log.info("Loading Falcon Perception (%s)...", FALCON_ID)
            _falcon = AutoModelForCausalLM.from_pretrained(FALCON_ID, **kw)
        except Exception as e:  # noqa: BLE001
            _load_error = f"{type(e).__name__}: {e}"
            raise RuntimeError(_load_error) from e


def detect_falcon(image_path, query):
    """Falcon on an image file -> [{'bbox': [x1, y1, x2, y2]}] in pixels of that image, as returned."""
    global _infer_error
    ensure_falcon()
    from PIL import Image
    img = Image.open(image_path).convert("RGB")
    w, h = img.size
    try:
        with _lock:
            preds = _falcon.generate(img, query, compile=FALCON_COMPILE)[0]
    except Exception as e:  # noqa: BLE001
        _infer_error = f"{type(e).__name__}: {e}"
        raise RuntimeError(_infer_error) from e
    dets = []
    for p in preds:
        cx, cy = p["xy"]["x"], p["xy"]["y"]
        bh, bw = p["hw"]["h"], p["hw"]["w"]
        dets.append({"bbox": [max(0, int((cx - bw / 2) * w)), max(0, int((cy - bh / 2) * h)),
                              min(w, int((cx + bw / 2) * w)), min(h, int((cy + bh / 2) * h))]})
    return dets


# ----------------------------------------------------------- Gemma grounding (box_2d)
def parse_boxes(text):
    """Gemma answer -> [[y_min, x_min, y_max, x_max], ...] normalised 0-1000 (tolerates ```json fences,
    extra prose and truncated output)."""
    m = re.search(r"```(?:json)?\s*(.*?)```", text or "", re.DOTALL)
    blob = m.group(1) if m else (text or "")
    data = None
    try:
        data = json.loads(blob)
    except Exception:  # noqa: BLE001
        m2 = re.search(r"\[.*\]", blob, re.DOTALL)
        if m2:
            try:
                data = json.loads(m2.group())
            except Exception:  # noqa: BLE001
                data = None
    if data is None:  # salvage individual objects from truncated output
        data = []
        for om in re.finditer(r"\{[^{}]*\}", blob):
            try:
                data.append(json.loads(om.group()))
            except Exception:  # noqa: BLE001
                pass
    if isinstance(data, dict):
        data = data.get("boxes") or data.get("objects") or [data]
    out = []
    for it in data if isinstance(data, list) else []:
        box = it.get("box_2d") if isinstance(it, dict) else None
        if isinstance(box, list) and len(box) == 4:
            try:
                out.append([float(v) for v in box])
            except Exception:  # noqa: BLE001
                pass
    return out
