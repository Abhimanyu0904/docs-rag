"""Lightweight dataclasses for the eval system (stdlib only, no Pydantic)."""
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path


@dataclass
class EvalCase:
    id: str
    question: str
    mode: str | None = None
    libraries: list[str] | None = None              # retrieval override
    expected_intent: str | None = None              # rag | metadata
    expected_libraries: list[str] = field(default_factory=list)
    expected_paths_any: list[str] = field(default_factory=list)
    expected_paths_all: list[str] = field(default_factory=list)
    expected_symbols_any: list[str] = field(default_factory=list)
    expected_symbols_all: list[str] = field(default_factory=list)
    required_answer_terms: list[str] = field(default_factory=list)
    forbidden_answer_terms: list[str] = field(default_factory=list)
    requires_code: bool = False
    requires_citation: bool = False
    expect_refusal: bool = False
    max_total_ms: int | None = None
    notes: str = ""

    @staticmethod
    def from_dict(d: dict) -> "EvalCase":
        allowed = EvalCase.__dataclass_fields__.keys()
        return EvalCase(**{k: v for k, v in d.items() if k in allowed})


def load_cases(path: str | Path) -> list[EvalCase]:
    cases = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        cases.append(EvalCase.from_dict(json.loads(line)))
    return cases


@dataclass
class Check:
    name: str
    status: str        # "pass" | "fail" | "skip"
    detail: str = ""


@dataclass
class CaseResult:
    id: str
    question: str
    predicted_mode: str = ""
    detected_libraries: list[str] = field(default_factory=list)
    retrieved_paths: list[str] = field(default_factory=list)       # post-rerank
    retrieved_symbols: list[str] = field(default_factory=list)     # post-rerank
    retrieved_libraries: list[str] = field(default_factory=list)
    retrieved_pre_paths: list[str] = field(default_factory=list)   # pre-rerank (diagnostics)
    retrieved_pre_symbols: list[str] = field(default_factory=list)
    rerank_effect: str | None = None        # "helped" | "hurt" | "same" | None
    # --- hybrid-retrieval diagnostics ---
    pool_size: int = 0
    source_counts: dict = field(default_factory=dict)   # {dense, bm25, both, symbol}
    expected_found_by: str | None = None                # dense | bm25 | both | none | n/a
    pre_pool: list = field(default_factory=list)        # top pre-rerank: path/source/scores
    hit_at_k: bool | None = None
    mrr: float | None = None                # post-rerank
    mrr_pre_rerank: float | None = None     # pre-rerank
    recall_at_k: float | None = None
    answer: str | None = None
    n_sources: int = 0
    metrics: dict = field(default_factory=dict)        # numeric extras
    latency_ms: dict = field(default_factory=dict)     # retrieval/rerank/ttft/total
    checks: list[Check] = field(default_factory=list)
    passed: bool = True

    def add(self, name, ok, detail=""):
        status = "pass" if ok else "fail"
        self.checks.append(Check(name, status, detail))
        if not ok:
            self.passed = False

    def skip(self, name, detail=""):
        self.checks.append(Check(name, "skip", detail))


@dataclass
class EvalRunResult:
    timestamp: str
    git_commit: str | None
    model: str
    generate: bool
    quick: bool
    libraries: list[str]
    dataset: str
    cases: list[CaseResult] = field(default_factory=list)
    aggregate: dict = field(default_factory=dict)
    thresholds: dict = field(default_factory=dict)
    threshold_pass: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_json(path: str | Path) -> dict:
        return json.loads(Path(path).read_text())
