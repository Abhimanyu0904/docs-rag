"""Route questions: repo/version/environment metadata vs. normal RAG.

Metadata questions get a deterministic local lookup instead of vector search,
so version/commit/branch answers are exact rather than LLM-guessed.

Within metadata questions we separate three intents so we don't leak the
installed package version into pure GitHub-repo questions:
  - repo intent      -> the indexed Git clone (commit/branch/tag/version.txt)
  - installed intent -> the package in this venv (importlib.metadata)
  - compare intent    -> the user explicitly wants both side by side
"""
import re

from configs import registry
from rag.retrieval import detect_libraries
from indexer.repo_store import load_all

# Patterns that signal a repo/version/environment question at all.
_META_PATTERNS = [
    r"\bcommit\b",
    r"\bbranch\b",
    r"\btag\b",
    r"version\.txt",
    r"\bindexed\b",
    r"\bwhat version\b",
    r"\bwhich version\b",
    r"\brepo(sitory)? version\b",
    r"\binstalled\b",
    r"\bam i using\b",
    r"\bi am using\b",
    r"\bversion am i\b",
    r"\bversion of (pytorch|torch)\b",
    r"\b(pytorch|torch) version\b",
    r"\bdirty\b",
    r"\bvenv\b",
]

# "Look at the indexed GitHub repo / Git clone."
_REPO_PATTERNS = [
    r"\bgithub\b",
    r"\brepo(sitory)?\b",
    r"\bindexed\b",
    r"version\.txt",
    r"\bcommit\b",
    r"\bbranch\b",
    r"\btag\b",
    r"\bdirty\b",
    r"\bthe docs\b",
    r"\bthese docs\b",
]

# "Look at the package installed in this environment."
_INSTALLED_PATTERNS = [
    r"\binstalled\b",
    r"\bvenv\b",
    r"\bvirtual ?env(ironment)?\b",
    r"\bam i using\b",
    r"\bi am using\b",
    r"\bi'm using\b",
    r"\bi use\b",
    r"\bmy (pytorch|torch)\b",
    r"\bmy [a-z ]*version\b",     # "my installed version", "my local version"
    r"\blocal(ly)?\b",
    r"\bin (my|this) environment\b",
]

# "Is the index fresh?" — needs a remote check (git fetch), not just stored metadata.
_FRESHNESS_PATTERNS = [
    r"\bup to date\b",
    r"\bup-to-date\b",
    r"\bstale\b",
    r"\bout of date\b",
    r"\boutdated\b",
    r"\bbehind\b",
    r"\bin sync\b",
    r"\bneed(s)? (a )?(refresh|updat)",
    r"\bany (new )?updates\b",
]

# "Compare the two."
_COMPARE_PATTERNS = [
    r"\bsame as\b",
    r"\bcompare(d)?\b",
    r"\bdiffer",
    r"\bdifference\b",
    r"\bvs\.?\b",
    r"\bversus\b",
    r"\bmatch(es|ing)?\b",
]


def _any(patterns, ql: str) -> bool:
    return any(re.search(p, ql) for p in patterns)


def is_metadata_question(q: str) -> bool:
    return _any(_META_PATTERNS, q.lower())


def is_repo_intent(q: str) -> bool:
    return _any(_REPO_PATTERNS, q.lower())


def is_installed_intent(q: str) -> bool:
    return _any(_INSTALLED_PATTERNS, q.lower())


def is_compare_intent(q: str) -> bool:
    return _any(_COMPARE_PATTERNS, q.lower())


def is_freshness_question(q: str) -> bool:
    """Stale / up-to-date / behind questions — need a live remote check."""
    return _any(_FRESHNESS_PATTERNS, q.lower())


def predicted_mode(q: str) -> str:
    """Which pipeline path a question routes to: 'metadata' or 'rag'.

    Mirrors pipeline._deterministic so evals can check routing without generating.
    """
    return "metadata" if (is_freshness_question(q) or is_metadata_question(q)) else "rag"


def library_for_question(q: str) -> str:
    """Best-guess library; default to the first indexed/configured one."""
    libs = detect_libraries(q)
    if libs:
        return libs[0]
    indexed = list(load_all().keys())
    if indexed:
        return indexed[0]
    configured = registry.libraries()
    return configured[0] if configured else "pytorch"
