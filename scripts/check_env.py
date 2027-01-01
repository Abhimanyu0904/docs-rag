"""Is this environment compatible with a library? Compares its declared
requirements (at a version, or latest) against what's installed here.

    venv/bin/python -m scripts.check_env peft
    venv/bin/python -m scripts.check_env peft 0.10

Answers the concrete "will it work for me / what do I need to change" question,
grounded in the packaging file at the tag and this venv's installed versions.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag import dependency_info as di


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return
    library = args[0]
    version = args[1] if len(args) > 1 and re.match(r"^\d", args[1]) else None
    print(di.explain(di.check_environment(library, version)))


if __name__ == "__main__":
    main()
