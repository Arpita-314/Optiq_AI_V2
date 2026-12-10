"""Local SQLite experiment records; no authentication or multi-tenant isolation."""
import sqlite3, json
from pathlib import Path
from uuid import uuid4
from datetime import datetime, timezone
from .core import trace

class RunStore:
    def __init__(self,path):
        self.path=str(Path(path))
        with sqlite3.connect(self.path) as db:
            db.execute("CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, created TEXT NOT NULL, digest TEXT NOT NULL, payload TEXT NOT NULL)")
    def save(self,payload):
        t=trace(payload); run_id=str(uuid4()); created=datetime.now(timezone.utc).isoformat()
        with sqlite3.connect(self.path) as db:
            db.execute("INSERT INTO runs VALUES (?,?,?,?)",(run_id,created,t["sha256"],json.dumps(t["payload"],allow_nan=False)))
        return self.get(run_id)
    def get(self,run_id):
        with sqlite3.connect(self.path) as db:
            row=db.execute("SELECT id,created,digest,payload FROM runs WHERE id=?",(run_id,)).fetchone()
        if row is None: return None
        payload=json.loads(row[3])
        if trace(payload)["sha256"]!=row[2]: raise ValueError("Record integrity mismatch")
        return {"id":row[0],"created":row[1],"sha256":row[2],"payload":payload}
    def list(self,limit=20):
        if not isinstance(limit,int) or not 1<=limit<=100: raise ValueError("Invalid limit")
        with sqlite3.connect(self.path) as db:
            rows=db.execute("SELECT id,created,digest FROM runs ORDER BY created DESC LIMIT ?",(limit,)).fetchall()
        return [{"id":r[0],"created":r[1],"sha256":r[2]} for r in rows]
