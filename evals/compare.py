"""Compare two eval run JSONs and flag regressions."""

# metric -> (higher_is_better, min_delta_to_flag)
_METRICS = {
    "pass_rate": (True, 0.0),
    "router_intent_acc": (True, 0.0),
    "hit@k_rate": (True, 0.0),
    "symbol@1_rate": (True, 0.0),
    "mrr": (True, 0.01),
    "recall": (True, 0.01),
    "citation_validity": (True, 0.0),
    "required_terms_rate": (True, 0.0),
    "forbidden_clean_rate": (True, 0.0),
    "total_ms_avg": (False, 0.0),     # latency: lower is better
}

# latency may legitimately rise this much (×) before we flag it (machine-dependent)
LATENCY_TOLERANCE = 1.5


def compare(current: dict, baseline: dict) -> dict:
    cur, base = current["aggregate"], baseline["aggregate"]
    regressions, improvements = [], []

    for metric, (higher_better, min_delta) in _METRICS.items():
        c, b = cur.get(metric), base.get(metric)
        if c is None or b is None:
            continue
        delta = round(c - b, 4)
        if higher_better:
            if delta < -min_delta:
                regressions.append({"metric": metric, "baseline": b,
                                    "current": c, "delta": delta})
            elif delta > min_delta:
                improvements.append({"metric": metric, "baseline": b,
                                    "current": c, "delta": delta})
        else:  # lower is better (latency)
            if b and c > b * LATENCY_TOLERANCE:
                regressions.append({"metric": metric, "baseline": b, "current": c,
                                    "delta": delta, "note": f">{LATENCY_TOLERANCE}x"})

    # newly failing cases
    base_pass = {c["id"] for c in baseline["cases"] if c["passed"]}
    cur_fail = {c["id"] for c in current["cases"] if not c["passed"]}
    newly_failing = sorted(base_pass & cur_fail)
    if newly_failing:
        regressions.append({"metric": "cases", "newly_failing": newly_failing})

    return {
        "has_regression": bool(regressions),
        "regressions": regressions,
        "improvements": improvements,
    }


def format_comparison(cmp: dict) -> str:
    lines = ["# Eval comparison vs baseline", ""]
    if not cmp["regressions"]:
        lines.append("✅ No regressions.")
    else:
        lines.append("## ❌ Regressions")
        for r in cmp["regressions"]:
            if "newly_failing" in r:
                lines.append(f"- Newly failing cases: {', '.join(r['newly_failing'])}")
            else:
                lines.append(f"- {r['metric']}: {r['baseline']} → {r['current']} "
                             f"(Δ {r['delta']})" + (f" {r.get('note','')}"))
    if cmp["improvements"]:
        lines.append("")
        lines.append("## ✅ Improvements")
        for r in cmp["improvements"]:
            lines.append(f"- {r['metric']}: {r['baseline']} → {r['current']} (Δ {r['delta']})")
    return "\n".join(lines)
