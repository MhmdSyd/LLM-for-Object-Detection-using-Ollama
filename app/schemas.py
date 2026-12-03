"""JSON schema, prompt rendering and answer parsing for "Vision model only" mode. Pure functions."""
import json
import re

from .config import MAX_STAMPS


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
