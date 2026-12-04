"""SQLite access: runs, pages and the AI call log."""
import sqlite3
from contextlib import contextmanager

from .config import DB_PATH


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
        for col, ddl in (("max_tokens", "INTEGER DEFAULT 2048"), ("page_timeout", "INTEGER DEFAULT 60"),
                         ("mode", "TEXT DEFAULT 'llm'"),  # runs made by older versions keep their old mode name
                         ("query", "TEXT"), ("sources_json", "TEXT")):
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




def update_page(page_id: int, **fields):
    sets = ", ".join(f"{k}=?" for k in fields)
    with db() as c:
        c.execute(f"UPDATE pages SET {sets} WHERE id=?", (*fields.values(), page_id))


def add_page(run_id, n, w, h, source):
    with db() as c:
        c.execute("INSERT INTO pages (run_id,page_no,width,height,status,source) VALUES (?,?,?,?,'pending',?)",
                  (run_id, n, w, h, source))
