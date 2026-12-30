"""Online feature store.

Local default: SQLite (or in-memory). If REDIS_URL is set and redis-py is
installed, Redis is used. Cloud mapping: Vertex AI Feature Store online
serving / Memorystore Redis (see docs/gcp-mapping.md).
"""
from __future__ import annotations
import json, os, sqlite3, threading

class InMemoryStore:
    def __init__(self): self._d = {}; self._lock = threading.Lock()
    def put(self, key, value):
        with self._lock: self._d[key] = value
    def get(self, key):
        with self._lock: return self._d.get(key)

class SQLiteStore:
    def __init__(self, path="artifacts/online_store.db"):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._con = sqlite3.connect(path, check_same_thread=False)
        self._lock = threading.Lock()
        self._con.execute("CREATE TABLE IF NOT EXISTS features (key TEXT PRIMARY KEY, value TEXT)")
        self._con.commit()
    def put(self, key, value):
        with self._lock:
            self._con.execute("INSERT OR REPLACE INTO features VALUES (?,?)",
                              (key, json.dumps(value)))
            self._con.commit()
    def get(self, key):
        with self._lock:
            row = self._con.execute("SELECT value FROM features WHERE key=?", (key,)).fetchone()
        return json.loads(row[0]) if row else None

class RedisStore:
    def __init__(self, url):
        import redis  # optional dependency
        self._r = redis.Redis.from_url(url, decode_responses=True)
    def put(self, key, value): self._r.set(key, json.dumps(value))
    def get(self, key):
        v = self._r.get(key)
        return json.loads(v) if v else None

def get_store():
    url = os.environ.get("REDIS_URL")
    if url:
        try:
            return RedisStore(url)
        except Exception:
            pass  # fall back to local store; API must stay up
    if os.environ.get("ONLINE_STORE", "sqlite") == "memory":
        return InMemoryStore()
    return SQLiteStore(os.environ.get("ONLINE_STORE_PATH", "artifacts/online_store.db"))
