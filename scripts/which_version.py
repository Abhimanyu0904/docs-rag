"""Which release introduced an API symbol? Grounded in the local clone's git tags.

    venv/bin/python -m scripts.which_version pytorch torch.compile
    venv/bin/python -m scripts.which_version pytorch scaled_dot_product_attention
    venv/bin/python -m scripts.which_version torch.compile          # library inferred

Unlike asking an LLM, this reads the actual tag history, so the answer is a fact,
not a guess. Run scripts.fetch_tags first for libraries cloned shallow.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from configs import registry
from rag import version_archaeology as va


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return
    if len(args) == 1:  # only a symbol -> search all libraries
        symbol, libs = args[0], registry.libraries()
    else:
        symbol, libs = args[1], [args[0]]
    result = va.find_best(symbol, libs)
    print(va.explain(result))


if __name__ == "__main__":
    main()
