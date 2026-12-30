"""Deepen a library's local clone so version lookup works (tags + history).

    venv/bin/python -m scripts.fetch_tags            # all configured libraries
    venv/bin/python -m scripts.fetch_tags pytorch    # just one

Clones are shallow (depth 1) by default so indexing stays fast. Version
archaeology (rag.version_archaeology) needs the full tag history to find which
release introduced a symbol, so run this once per library you want to query that
way. It only fetches — it never touches the working tree or current checkout.
"""
import sys
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs.settings import ROOT
from configs import registry
from indexer import git


def _is_shallow(repo_dir: Path) -> bool:
    out, ok = git._run(repo_dir, ["rev-parse", "--is-shallow-repository"])
    return ok and out == "true"


def fetch_tags(library: str) -> None:
    cfg = registry.config_for(library)
    if not cfg:
        print(f"[{library}] not configured. skipping.")
        return
    repo_dir = (ROOT / cfg["local_path"]).resolve()
    if not (repo_dir / ".git").exists():
        print(f"[{library}] no local clone at {repo_dir}. skipping.")
        return

    before = len(git.stable_release_tags(repo_dir))
    args = ["fetch", "--tags"]
    if _is_shallow(repo_dir):
        print(f"[{library}] shallow clone — unshallowing (downloads full history)…")
        args.append("--unshallow")
    print(f"[{library}] git {' '.join(args)} …")
    r = subprocess.run(["git", "-C", str(repo_dir), *args],
                       capture_output=True, text=True)
    if r.returncode != 0:
        # --unshallow fails if already complete; retry without it.
        if "--unshallow" in args:
            subprocess.run(["git", "-C", str(repo_dir), "fetch", "--tags"],
                          capture_output=True, text=True)
        else:
            print(f"[{library}] fetch failed: {r.stderr.strip()[:200]}")
            return
    after = len(git.stable_release_tags(repo_dir))
    print(f"[{library}] stable release tags: {before} -> {after}")


def main():
    libs = sys.argv[1:] or registry.libraries()
    for lib in libs:
        fetch_tags(lib)


if __name__ == "__main__":
    main()
