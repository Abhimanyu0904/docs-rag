"""Quick manual check of repo + installed-package metadata.
    venv/bin/python -m scripts.check_metadata
"""
import sys
import json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from indexer.repo_store import load_all
from rag.metadata_answers import installed_for_library


def main():
    repos = load_all()
    if not repos:
        print("No repo metadata yet. Run: venv/bin/python -m scripts.index_repo")
        return
    for library, meta in repos.items():
        print(f"=== {library} (indexed repo) ===")
        print(json.dumps(meta, indent=2))
        inst = installed_for_library(library)
        print(f"=== {library} (installed package) ===")
        print(json.dumps(inst, indent=2))
        print()


if __name__ == "__main__":
    main()
