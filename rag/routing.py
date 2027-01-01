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
from rag.retrieval import detect_libraries, _DOTTED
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


# "When/which version did symbol X appear/change?" — answered by git-tag
# archaeology (rag.version_archaeology), not repos.json. Only fires when a concrete
# symbol can be extracted; otherwise it falls through to metadata/RAG.
_VERSION_LOOKUP_PATTERNS = [
    r"\bwhen (was|did)\b.*\b(add|introduc|remov|deprecat|land|appear|ship)",
    r"\bwhich version\b.*\b(add|introduc|remov|deprecat|support|has|have|need|require|exist)",
    r"\bwhat version\b.*\b(add|introduc|remov|deprecat|support|has|have|need|require|exist|for)",
    r"\b(introduced|added|removed|deprecated|available|supported) in (which|what) version\b",
    r"\bminimum version\b",
    r"\bhas no attribute\b",
    r"\bcannot import name\b",
    r"\bwhat version.*\bdo i need\b",
]

_ERROR_NAME_PATTERNS = [
    r"has no attribute ['\"]?([A-Za-z_]\w+)['\"]?",
    r"cannot import name ['\"]?([A-Za-z_]\w+)['\"]?",
]


def _any(patterns, ql: str) -> bool:
    return any(re.search(p, ql) for p in patterns)


def _looks_like_symbol(tok: str) -> bool:
    return tok.lower() not in ("e.g", "i.e", "etc") and len(tok) >= 5


def extract_symbol(q: str, library: str | None = None) -> str | None:
    """Pull the API symbol a version question is about, qualified where possible.

    'which version added torch.compile'          -> torch.compile
    "AttributeError: ... has no attribute 'compile'" -> torch.compile (prefixed)
    'when was scaled_dot_product_attention added' -> prefixed via symbol_prefixes
    """
    prefixes = registry.symbol_prefixes(library) if library else []

    def qualify(name: str) -> str:
        if "." in name:
            return name
        return f"{prefixes[0]}{name}" if prefixes else name

    # 1a. Errors that name the module too: qualify with it (most precise).
    m = re.search(r"module ['\"]([\w.]+)['\"] has no attribute ['\"]?([A-Za-z_]\w+)", q)
    if m:
        return f"{m.group(1)}.{m.group(2)}"
    m = re.search(r"cannot import name ['\"]?([A-Za-z_]\w+)['\"]? from ['\"]([\w.]+)['\"]", q)
    if m:
        return f"{m.group(2)}.{m.group(1)}"
    # 1b. Attribute/import errors without a clear module: qualify via library.
    for pat in _ERROR_NAME_PATTERNS:
        m = re.search(pat, q)
        if m:
            return qualify(m.group(1))
    # 2. A dotted symbol written out in the question.
    dotted = [t for t in _DOTTED.findall(q) if _looks_like_symbol(t)]
    if dotted:
        # A follow-up rewrite prepends prior context ("…torch.compile…, what about
        # torch.save?") — the user's new symbol is the last one; else most specific.
        if re.search(r"in the context of", q, re.I):
            return dotted[-1]
        return max(dotted, key=len)
    # 3. A quoted/backticked bare identifier.
    m = re.search(r"[`'\"]([A-Za-z_]\w{3,})[`'\"]", q)
    if m:
        return qualify(m.group(1))
    # 4. An unquoted snake_case identifier (distinctive enough to be an API name).
    snake = re.findall(r"\b([a-z][a-z0-9]*(?:_[a-z0-9]+)+)\b", q)
    if snake:
        return qualify(max(snake, key=len))
    return None


def is_version_lookup_question(q: str, library: str | None = None) -> bool:
    return (_any(_VERSION_LOOKUP_PATTERNS, q.lower())
            and extract_symbol(q, library) is not None)


_ERROR_REPORT = re.compile(r"has no attribute|cannot import name", re.I)


def is_error_report(q: str) -> bool:
    """A pasted import/attribute error — warrants an installed-version diagnosis."""
    return bool(_ERROR_REPORT.search(q))


# "What does <lib> require / depend on / work with?" — answered from the packaging
# file at a tag (rag.dependency_info), not repos.json. Patterns are deliberately
# specific to *packaging* dependencies so they don't swallow usage questions about
# a framework's own "dependency injection" feature (e.g. FastAPI's Depends).
_DEP_PATTERNS = [
    r"\bdepend(s|ed)? on\b",
    r"\bdependenc(y|ies) (of|for)\b",
    r"\b(runtime|package|pip|install\w*) (dependenc(y|ies)|requirements?)\b",
    r"\brequirements? (of|for|to install)\b",
    r"\bcompatib\w*\b",
    r"\bwork(s)? with\b",
    r"\bversion of\b.*\b(need|require|depend|work|use)\b",
    r"\bwhat (does|do) .*(need|require|depend)\b",
]
# Usage/how-to framing is a RAG question, never a packaging-deps lookup.
_DEP_USAGE_GUARD = re.compile(r"\bhow\b|\bexample\b|show me|write (me )?code")
_DEP_STOPWORDS = {"a", "the", "any", "it", "this", "that", "to", "use", "run",
                  "them", "something", "anything", "install", "installing"}


def parse_dependency_query(q: str) -> dict | None:
    """(subject library, dependency-or-None, version-or-None) for a deps question.

    'what does peft require'            -> subject peft
    'does peft work with torch'         -> subject peft, dependency torch
    'what version of torch does peft need' -> subject peft, dependency torch
    'is fastapi compatible with pydantic 2' -> subject fastapi, dep pydantic, ver 2
    """
    ql = q.lower()
    libs = detect_libraries(q)
    if not libs:
        return None
    # First number is normally the subject's own version; in a follow-up rewrite the
    # prior version is prepended, so the user's new one (last) wins.
    nums = re.findall(r"\b(\d+\.\d+(?:\.\d+)?)\b", ql)
    version = (nums[-1] if nums and "in the context of" in ql
               else nums[0] if nums else None)

    dep = None
    depm = re.search(r"(?:works? with|compatible with|depends? on|needs?|"
                     r"requires?|supports?)\s+(?:the\s+)?([a-z][a-z0-9_.\-]{1,30})", ql)
    if depm:
        dep = depm.group(1)
    ofm = re.search(r"version of\s+([a-z][a-z0-9_.\-]{1,30})", ql)
    if ofm:
        dep = ofm.group(1)

    # Subject = a configured library that is NOT the dependency's own library.
    dep_libs = detect_libraries(dep) if dep else []
    rest = [l for l in libs if l not in dep_libs]
    subject = rest[0] if rest else libs[0]

    if dep in _DEP_STOPWORDS or (dep and subject in detect_libraries(dep)):
        dep = None
    return {"subject": subject, "dependency": dep, "version": version}


def is_dependency_question(q: str) -> bool:
    ql = q.lower()
    if _DEP_USAGE_GUARD.search(ql):
        return False
    return _any(_DEP_PATTERNS, ql) and parse_dependency_query(q) is not None


# "Will <lib> work in MY environment / do I have what it needs?" — compares the
# library's declared requirements against what's installed here. Requires an
# explicit environment signal so it doesn't swallow "what version do I have"
# (metadata) or usage questions.
_ENV_PATTERNS = [
    r"\bcompatible with my\b",
    r"\bmy (environment|env|setup|venv)\b",   # NOT "my installed version" (metadata)
    r"\bin my (environment|env|setup|venv)\b",
    r"\bwork(s)? (here|for me|in my|with my)\b",
    r"\bcheck my (environment|env|setup|dependenc\w+|install\w*)\b",
    r"\bdo i have (everything|what|the (right|correct))\b",
    r"\bis my .*(compatible|ready|set up) (with|for)\b",
]


def is_environment_check(q: str) -> bool:
    return _any(_ENV_PATTERNS, q.lower()) and parse_dependency_query(q) is not None


# "Which version of <subject> works with <dependency> [version]?" — the
# go-through-the-versions-and-pick-one question. Distinct from dependency/env
# because it's *choosing* a subject version, so it needs both a version-choosing
# intent and a compatibility cue naming another package.
_COMPAT_CUE = re.compile(r"\b(works? with|work with|compatible with|compatible w/|supports?)\b")
# Intent that the SUBJECT's version is what we're choosing — must sit before the
# cue ("version of peft works with…"). A "what version" after the cue refers to
# the dependency and is a plain dependency question, not a compat pick.
_COMPAT_INTENT = re.compile(r"\b(which|what)\b.*\bversion\b|\bwhich\s+[a-z]")


def parse_compat_query(q: str) -> dict | None:
    """(subject library, dependency, dep_version-or-None) for a compat-pick query."""
    ql = q.lower()
    cue = _COMPAT_CUE.search(ql)
    if not cue:
        return None
    left, right = ql[:cue.start()], ql[cue.end():]
    if not _COMPAT_INTENT.search(left):          # version-choosing intent is about the subject
        return None
    left_libs = detect_libraries(left)           # subject = the lib whose version we pick
    if not left_libs:
        return None
    subject = left_libs[0]
    dm = re.search(r"(?:my\s+installed\s+|installed\s+|the\s+|my\s+)?"
                   r"([a-z][a-z0-9_.\-]{1,30})", right)
    dep = dm.group(1) if dm else None
    if not dep or dep in _DEP_STOPWORDS or subject in detect_libraries(dep):
        return None
    # Last number wins: a follow-up rewrite prepends the prior turn's "torch 2.5",
    # but the user's new "what about 1.10?" comes later and is what they mean.
    vers = re.findall(r"\b(\d+(?:\.\d+){0,2})\b", right)
    return {"subject": subject, "dependency": dep, "dep_version": vers[-1] if vers else None}


def is_compat_question(q: str) -> bool:
    return parse_compat_query(q) is not None


# "ModuleNotFoundError: No module named 'X'" — is X a dependency of an indexed
# library, and which version? Answered from packaging, not RAG.
_MISSING_MODULE = re.compile(r"no module named ['\"]?([A-Za-z_][\w.]*)", re.I)


def parse_missing_module(q: str) -> str | None:
    m = _MISSING_MODULE.search(q)
    return m.group(1).split(".")[0] if m else None  # top-level package


def is_missing_module_question(q: str) -> bool:
    return parse_missing_module(q) is not None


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


def predicted_mode(q: str, library: str | None = None) -> str:
    """Which pipeline path a question routes to: 'version', 'metadata', or 'rag'.

    Mirrors pipeline._deterministic so evals can check routing without generating.
    Version lookup is checked first: it needs a concrete symbol, so it won't
    swallow a plain "which version am I using" (that stays 'metadata').
    """
    if is_compat_question(q):
        return "compat"
    if is_missing_module_question(q):
        return "missing_module"
    if is_version_lookup_question(q, library):
        return "version"
    if is_environment_check(q):
        return "environment"
    if is_dependency_question(q):
        return "dependency"
    if is_freshness_question(q) or is_metadata_question(q):
        return "metadata"
    return "rag"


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
