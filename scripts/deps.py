"""What does a library depend on, at a given version? Read from the clone's tags.

    venv/bin/python -m scripts.deps peft                 # latest
    venv/bin/python -m scripts.deps peft 0.10            # at a version
    venv/bin/python -m scripts.deps peft torch           # does peft need torch?
    venv/bin/python -m scripts.deps peft torch 0.10      # ...at peft 0.10
    venv/bin/python -m scripts.deps compat peft torch    # newest peft for my torch
    venv/bin/python -m scripts.deps compat peft torch 1.10  # ...for torch 1.10

Grounded in the packaging file (pyproject.toml / setup.py) at the matching tag,
so the version bounds are facts, not guesses. Run scripts.fetch_tags first for
shallow clones.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag import dependency_info as di


def _is_version(tok: str) -> bool:
    return bool(re.match(r"^\d+(\.\d+)*$", tok))


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return
    if args[0] == "compat":
        _, library, dependency, *v = args + [None, None]
        if not dependency:
            print(__doc__)
            return
        dep_version = v[0] if v and v[0] and _is_version(v[0]) else None
        print(di.explain(di.compatible_versions(library, dependency, dep_version)))
        return
    library = args[0]
    rest = args[1:]
    version = rest.pop() if rest and _is_version(rest[-1]) else None
    dependency = rest[0] if rest else None
    if dependency:
        r = di.requires(library, dependency, version)
        r["_dep"] = dependency
    else:
        r = di.requirements(library, version)
    print(di.explain(r))


if __name__ == "__main__":
    main()
