r"""
================================================================================
1. PURPOSE & ROLE:
   - Module: scripts/eval_golden.py
   - Role: End-to-End Golden Evaluation Benchmark Runner for TrustRAG.
   - Purpose: Evaluates TrustRAG across a curated 6-query golden benchmark suite
     spanning DuckDB SQL aggregation, multi-document contract comparison (with
     cross-turn pronoun/bleed guards), narrative synthesis, Markdown table metric
     extraction, comparative paper analysis, and out-of-vault knowledge gap fallback.

2. INPUT (IP):
   - `eval/eval_set.json`: JSON array of golden benchmark cases specifying query,
     expected grounding mode, expected route, required factual substrings, expected
     source documents, and forbidden terms / zero-citation expectations.

3. PROCESS UNDER THE HOOD:
   - Initializes `TrustRAGPipeline` and hydrates the active vault directory via
     `ingest_directory()`.
   - Executes each golden query sequentially inside a dedicated evaluation thread
     via `pipeline.chat()` so multi-turn conversational rewriting and turn-level
     SQL state isolation are exercised authentically.
   - Grades mode accuracy, fact recall, document citation coverage, forbidden term
     violations, trust score / NLI verdict, and `stage_timings_ms` latency.
   - Renders a formatted Markdown scorecard table and aggregate summary metrics.
   - Persists detailed per-case and aggregate JSON results to
     `eval/reports/eval_YYYYMMDD_HHMMSS.json`.

4. OUTPUT (OP):
   - Stdout Markdown scorecard table and aggregate evaluation statistics.
   - Timestamped JSON evaluation artifact under `eval/reports/`.

5. LIBRARIES & DEPENDENCIES:
   - datetime, json, pathlib, re, sys, time, typing.
   - src.common.schemas (GroundingMode).
   - src.main (TrustRAGPipeline).
================================================================================
"""

from datetime import datetime
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.schemas import GroundingMode
from src.main import TrustRAGPipeline


def _normalize_mode(raw_mode: Any) -> str:
    """Normalize GroundingMode enum or string to 'CLOSED_WORLD' or 'OPEN_WORLD_FALLBACK'."""
    if isinstance(raw_mode, GroundingMode):
        return raw_mode.value
    val = str(getattr(raw_mode, "value", raw_mode)).upper()
    return "OPEN_WORLD_FALLBACK" if "OPEN_WORLD" in val else "CLOSED_WORLD"


def _compute_trust_pct(report: Any, actual_mode: str) -> float:
    """Extract normalized 0-100 Trust Score percentage."""
    if actual_mode == "OPEN_WORLD_FALLBACK":
        return 0.0
    raw_score = getattr(report, "trust_score", None)
    if raw_score is None:
        raw_score = getattr(report, "faithfulness_score", 0.0) or 0.0
    val = float(raw_score)
    return round(val * 100.0, 1) if val <= 1.0 else round(val, 1)


def evaluate_case(
    pipeline: TrustRAGPipeline,
    case: Dict[str, Any],
    user_id: str,
    thread_id: str,
) -> Dict[str, Any]:
    """Execute and score a single golden evaluation benchmark case."""
    case_id = case["id"]
    query = case["query"]
    expected_mode = case["expected_grounding_mode"]
    expected_facts: List[str] = case.get("expected_facts", [])
    expected_docs: List[str] = case.get("expected_docs", [])
    forbidden_terms: List[str] = case.get("forbidden_terms", [])
    expect_zero_cits = bool(case.get("expect_zero_vault_citations", False))

    t0 = time.perf_counter()
    report = pipeline.chat(user_query=query, user_id=user_id, thread_id=thread_id)
    wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    draft = getattr(report, "draft_text", "") or ""
    actual_mode = _normalize_mode(getattr(report, "grounding_mode", GroundingMode.CLOSED_WORLD))
    mode_match = actual_mode == expected_mode

    matched_facts = [f for f in expected_facts if f.lower() in draft.lower()]
    fact_recall = (len(matched_facts) / len(expected_facts)) if expected_facts else 1.0

    forbidden_hits = [term for term in forbidden_terms if term.lower() in draft.lower()]

    citation_tags = re.findall(r"\[Doc-\d+\]", draft)
    zero_citation_ok = (len(citation_tags) == 0 and len(getattr(report, "provenance_map", {}) or {}) == 0) if expect_zero_cits else True

    retrieved_doc_ids = sorted({
        getattr(c, "doc_id", "")
        for c in (getattr(pipeline, "last_retrieved_contexts", []) or [])
        if getattr(c, "doc_id", None)
    })
    provenance_doc_ids = sorted({
        getattr(coord, "doc_id", "")
        for coord in (getattr(report, "provenance_map", {}) or {}).values()
        if getattr(coord, "doc_id", None)
    })
    all_seen_docs = sorted(set(retrieved_doc_ids) | set(provenance_doc_ids))
    matched_docs = [
        exp for exp in expected_docs
        if any(exp.lower() in doc_id.lower() for doc_id in all_seen_docs)
    ]

    trust_pct = _compute_trust_pct(report, actual_mode)
    verdict = getattr(report, "verdict", None) or getattr(report, "action", "PASS")
    gap_reason = getattr(report, "gap_reason", None)
    verdict_display = f"{verdict} ({gap_reason})" if gap_reason else str(verdict)

    stage_timings = dict(getattr(report, "stage_timings_ms", {}) or {})
    total_ms = float(stage_timings.get("total", wall_ms))

    return {
        "id": case_id,
        "category": case.get("category", "general"),
        "query": query,
        "expected_grounding_mode": expected_mode,
        "actual_grounding_mode": actual_mode,
        "mode_match": mode_match,
        "expected_route": case.get("expected_route"),
        "actual_route": getattr(report, "route", None) or getattr(pipeline, "last_route", None),
        "expected_facts": expected_facts,
        "matched_facts": matched_facts,
        "missed_facts": [f for f in expected_facts if f not in matched_facts],
        "fact_recall": round(fact_recall, 4),
        "expected_docs": expected_docs,
        "matched_docs": matched_docs,
        "seen_docs": all_seen_docs,
        "forbidden_hits": forbidden_hits,
        "citation_tags_count": len(citation_tags),
        "zero_citation_ok": zero_citation_ok,
        "trust_score_pct": trust_pct,
        "verdict": verdict,
        "gap_reason": gap_reason,
        "verdict_display": verdict_display,
        "total_ms": round(total_ms, 1),
        "stage_timings_ms": stage_timings,
        "draft_preview": draft[:400],
    }


def run_benchmark(eval_path: Path, report_dir: Path) -> Dict[str, Any]:
    """Load golden cases, run pipeline sequentially, print scorecard, and save JSON report."""
    with open(eval_path, "r", encoding="utf-8") as f:
        cases: List[Dict[str, Any]] = json.load(f)

    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    eval_user_id = "default_user"
    eval_thread_id = f"golden_eval_{run_stamp}"

    pipeline = TrustRAGPipeline()
    try:
        pipeline.ingest_directory(
            directory_path=pipeline.active_source_dir,
            force_reindex=False,
            user_id=eval_user_id,
            thread_id=None,
        )

        results: List[Dict[str, Any]] = []
        for case in cases:
            print(f"\n[GoldenEval] Running {case['id']} ({case.get('category', '')})...")
            res = evaluate_case(
                pipeline=pipeline,
                case=case,
                user_id=eval_user_id,
                thread_id=eval_thread_id,
            )
            results.append(res)
    finally:
        pipeline.close()

    # Print Markdown Scorecard Table
    print("\n" + "=" * 88)
    print("TrustRAG Golden Evaluation Scorecard")
    print("=" * 88)
    print("| ID | Mode Match | Fact Recall | Trust / Verdict | Total (ms) |")
    print("| :--- | :--- | :--- | :--- | :--- |")
    for r in results:
        mode_str = "PASS" if r["mode_match"] else f"FAIL ({r['actual_grounding_mode']})"
        if not r["zero_citation_ok"] or r["forbidden_hits"]:
            mode_str += " [WARN]"
        total_f = len(r["expected_facts"])
        hit_f = len(r["matched_facts"])
        recall_str = f"{r['fact_recall'] * 100:.0f}% ({hit_f}/{total_f})" if total_f else "N/A"
        trust_str = f"{r['trust_score_pct']:.1f}% {r['verdict_display']}"
        print(f"| {r['id']} | {mode_str} | {recall_str} | {trust_str} | {r['total_ms']:.1f} |")

    # Aggregate Summary Stats
    total_cases = len(results)
    mode_accuracy = (sum(1 for r in results if r["mode_match"]) / total_cases * 100.0) if total_cases else 0.0
    avg_fact_recall = (sum(r["fact_recall"] for r in results) / total_cases * 100.0) if total_cases else 0.0

    closed_expected = [r for r in results if r["expected_grounding_mode"] == "CLOSED_WORLD"]
    avg_closed_trust = (
        sum(r["trust_score_pct"] for r in closed_expected) / len(closed_expected)
        if closed_expected else 0.0
    )
    avg_latency_ms = (sum(r["total_ms"] for r in results) / total_cases) if total_cases else 0.0

    summary = {
        "timestamp": run_stamp,
        "total_cases": total_cases,
        "mode_accuracy_pct": round(mode_accuracy, 1),
        "avg_fact_recall_pct": round(avg_fact_recall, 1),
        "avg_closed_world_trust_score_pct": round(avg_closed_trust, 1),
        "avg_latency_ms": round(avg_latency_ms, 1),
    }

    print("\nAggregate Summary:")
    print(f"- Mode Accuracy:                 {summary['mode_accuracy_pct']:.1f}% ({sum(1 for r in results if r['mode_match'])}/{total_cases})")
    print(f"- Avg Fact Recall:               {summary['avg_fact_recall_pct']:.1f}%")
    print(f"- Avg Trust Score (Closed-World):{summary['avg_closed_world_trust_score_pct']:.1f}%")
    print(f"- Avg Latency:                   {summary['avg_latency_ms']:.1f} ms")

    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"eval_{run_stamp}.json"
    payload = {"summary": summary, "results": results}
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved detailed report -> {report_path}")
    return payload


def main() -> None:
    eval_path = PROJECT_ROOT / "eval" / "eval_set.json"
    report_dir = PROJECT_ROOT / "eval" / "reports"
    run_benchmark(eval_path=eval_path, report_dir=report_dir)


if __name__ == "__main__":
    main()
