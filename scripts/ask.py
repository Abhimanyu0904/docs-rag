"""Ask a question from the command line (streams the answer as it generates).
    venv/bin/python -m scripts.ask "how do I save and load a pytorch model?"
    venv/bin/python -m scripts.ask --no-stream "..."   # wait for the full answer
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag.store import Store
from pipeline import answer_question, answer_question_stream


def _print_sources(sources):
    if sources:
        print("\nSources:")
        for s in sources:
            print(f"  [{s['n']}] {s['library']} – {s['file']}  ({s['distance']})")
            print(f"       {s['url']}")


def main():
    args = [a for a in sys.argv[1:] if a != "--no-stream"]
    stream = "--no-stream" not in sys.argv
    if not args:
        print('usage: python -m scripts.ask "your question"')
        raise SystemExit(1)
    question = " ".join(args)
    store = Store()

    if not stream:
        res = answer_question(question, store)
        print(f"\n[mode: {res.get('mode')}]\n")
        print(res["answer"])
        _print_sources(res["sources"])
        return

    sources = []
    for event in answer_question_stream(question, store):
        if event["type"] == "meta":
            print(f"\n[mode: {event['mode']}]\n")
        elif event["type"] == "token":
            print(event["text"], end="", flush=True)
        elif event["type"] == "sources":
            sources = event["sources"]
    print()
    _print_sources(sources)


if __name__ == "__main__":
    main()
