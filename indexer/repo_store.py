"""Tiny JSON store for repo-level metadata at .metadata/repos.json.

Keyed by library name. Written during indexing, read during ask.
JSON (not SQLite) — the project has no SQLite and this stays simple/local.
"""
import json
from configs.settings import ROOT

META_DIR = ROOT / ".metadata"
REPOS_JSON = META_DIR / "repos.json"


def load_all() -> dict:
    if not REPOS_JSON.exists():
        return {}
    try:
        return json.loads(REPOS_JSON.read_text())
    except Exception:
        return {}


def save_all(data: dict) -> None:
    META_DIR.mkdir(parents=True, exist_ok=True)
    REPOS_JSON.write_text(json.dumps(data, indent=2, sort_keys=True))


def upsert(library: str, meta: dict) -> None:
    data = load_all()
    data[library] = meta
    save_all(data)


def get(library: str) -> dict | None:
    return load_all().get(library)
