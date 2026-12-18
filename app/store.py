import sqlite3, json, uuid, time
from pathlib import Path
DB = Path(__file__).resolve().parent.parent / "jobs.db"
def _c():
    c = sqlite3.connect(DB); c.row_factory = sqlite3.Row
    c.execute("""CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, video_id TEXT,
      url TEXT, status TEXT, source TEXT, segments TEXT, created REAL, analysis TEXT)""")
    cols = [r[1] for r in c.execute("PRAGMA table_info(jobs)")]
    if "analysis" not in cols:
        c.execute("ALTER TABLE jobs ADD COLUMN analysis TEXT")
    return c
def create(video_id, url, source, segments, analysis=None):
    jid = uuid.uuid4().hex[:12]
    with _c() as c:
        c.execute("INSERT INTO jobs VALUES(?,?,?,?,?,?,?,?)",
                  (jid, video_id, url, "done", source,
                   json.dumps([s.to_dict() for s in segments], ensure_ascii=False),
                   time.time(), json.dumps(analysis or {}, ensure_ascii=False)))
    return jid
def get(jid):
    with _c() as c:
        r = c.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone()
    if not r: return None
    d = dict(r); d["segments"] = json.loads(d["segments"])
    d["analysis"] = json.loads(d.get("analysis") or "{}"); return d
def list_jobs(limit=20):
    with _c() as c:
        rows = c.execute("SELECT id,video_id,url,status,source,created FROM jobs ORDER BY created DESC LIMIT ?", (limit,)).fetchall()
    return [dict(r) for r in rows]
