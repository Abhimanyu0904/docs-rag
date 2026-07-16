"""Central, data-driven library registry loaded from configs/repos.yaml.

Everything library-specific (aliases for detection, the installed package name,
the display name, symbol namespace prefixes) lives in repos.yaml so adding a
library is config-only — no code changes.
"""
from functools import lru_cache

import yaml

from configs.settings import REPOS_YAML


@lru_cache(maxsize=1)
def _cfg() -> dict:
    return yaml.safe_load(REPOS_YAML.read_text())


def reload() -> None:
    """Drop the cached config (call after repos.yaml changes, e.g. adding a library)."""
    _cfg.cache_clear()


def repos() -> list[dict]:
    return _cfg().get("repos", [])


def defaults() -> dict:
    return _cfg().get("defaults", {})


def libraries() -> list[str]:
    return [r["library"] for r in repos()]


def _by_lib() -> dict[str, dict]:
    return {r["library"]: r for r in repos()}


def config_for(library: str) -> dict | None:
    return _by_lib().get(library)


def aliases_map() -> dict[str, set[str]]:
    """library -> set of lowercase trigger words (always includes the name)."""
    out = {}
    for r in repos():
        lib = r["library"]
        al = {a.lower() for a in r.get("aliases", [])}
        al.add(lib.lower())
        out[lib] = al
    return out


def package_for(library: str) -> str:
    r = _by_lib().get(library, {})
    return r.get("package", library)


def display_for(library: str) -> str:
    r = _by_lib().get(library, {})
    return r.get("display", library)


def symbol_prefixes(library: str) -> list[str]:
    """Namespace prefixes for exact-symbol lookup, e.g. pytorch -> ['torch.']."""
    r = _by_lib().get(library, {})
    return r.get("symbol_prefixes", [])
