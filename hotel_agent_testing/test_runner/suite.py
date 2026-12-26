"""Suite execution helpers shared by baseline and regression runs."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

from hotel_agent_testing.receptionist.adapter import HotelAgentAdapter
from hotel_agent_testing.scenarios.models import Scenario
from hotel_agent_testing.test_runner.conversation_runner import ConversationRunner


def run_suite(
    adapter: HotelAgentAdapter,
    scenarios: List[Scenario],
    *,
    workers: int = 1,
    fetch_pcm: bool = True,
    run_voice_checks: bool = True,
    progress: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> List[Dict[str, Any]]:
    runner = ConversationRunner(
        adapter=adapter, fetch_pcm=fetch_pcm, run_voice_checks=run_voice_checks
    )
    if workers <= 1 or len(scenarios) <= 1:
        results = []
        for scenario in scenarios:
            result = runner.run(scenario)
            results.append(result)
            if progress:
                progress(result)
        return results
    results_by_id: Dict[str, Dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(runner.run, scenario): scenario for scenario in scenarios}
        for future in as_completed(futures):
            scenario = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                result = {
                    "scenario_id": scenario.id,
                    "name": scenario.name,
                    "category": scenario.category,
                    "persona": scenario.persona,
                    "description": scenario.description,
                    "tags": scenario.tags,
                    "initial_language": scenario.initial_language,
                    "speaker": scenario.speaker,
                    "status": "failed",
                    "started_at": "",
                    "duration_ms": 0.0,
                    "turn_count": 0,
                    "greeting": {},
                    "transcript": [],
                    "checks": [],
                    "failure_count": 1,
                    "failures": [f"runner exception: {type(exc).__name__}: {exc}"],
                    "error": f"{type(exc).__name__}: {exc}",
                }
            results_by_id[scenario.id] = result
            if progress:
                progress(result)
    return [results_by_id[s.id] for s in scenarios if s.id in results_by_id]


def result_summary(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    failed = [r for r in results if r.get("status") != "passed"]
    by_category: Dict[str, Dict[str, int]] = {}
    for result in results:
        cat = result.get("category", "unknown")
        bucket = by_category.setdefault(cat, {"total": 0, "passed": 0, "failed": 0})
        bucket["total"] += 1
        if result.get("status") == "passed":
            bucket["passed"] += 1
        else:
            bucket["failed"] += 1
    return {
        "total": len(results),
        "passed": len(results) - len(failed),
        "failed": len(failed),
        "failed_ids": [r.get("scenario_id") for r in failed],
        "by_category": by_category,
        "total_failure_assertions": sum(len(r.get("failures") or []) for r in results),
        "total_duration_ms": round(sum(float(r.get("duration_ms") or 0.0) for r in results), 1),
    }


def save_results(
    results: List[Dict[str, Any]],
    *,
    results_path: Path | str,
    transcripts_dir: Optional[Path | str] = None,
    meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    results_path = Path(results_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    summary = result_summary(results)
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "meta": meta or {},
        "summary": summary,
        "results": results,
    }
    results_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if transcripts_dir:
        tdir = Path(transcripts_dir)
        tdir.mkdir(parents=True, exist_ok=True)
        for result in results:
            transcript_payload = {
                "scenario_id": result.get("scenario_id"),
                "name": result.get("name"),
                "category": result.get("category"),
                "persona": result.get("persona"),
                "description": result.get("description"),
                "tags": result.get("tags"),
                "status": result.get("status"),
                "duration_ms": result.get("duration_ms"),
                "greeting": result.get("greeting"),
                "transcript": result.get("transcript"),
                "failures": result.get("failures"),
            }
            (tdir / f"{result.get('scenario_id')}.json").write_text(
                json.dumps(transcript_payload, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
    return summary


def load_results(path: Path | str) -> List[Dict[str, Any]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return raw.get("results") if isinstance(raw, dict) else raw


def compare_results(
    baseline: List[Dict[str, Any]], candidate: List[Dict[str, Any]]
) -> Dict[str, Any]:
    base_map = {r.get("scenario_id"): r for r in baseline}
    cand_map = {r.get("scenario_id"): r for r in candidate}
    fixed = []
    broken = []
    still_failing = []
    still_passing = []
    for sid in sorted(set(base_map) | set(cand_map)):
        before = base_map.get(sid)
        after = cand_map.get(sid)
        if before is None or after is None:
            continue
        before_ok = before.get("status") == "passed"
        after_ok = after.get("status") == "passed"
        if not before_ok and after_ok:
            fixed.append(sid)
        elif before_ok and not after_ok:
            broken.append(sid)
        elif not before_ok and not after_ok:
            still_failing.append(sid)
        else:
            still_passing.append(sid)
    return {
        "fixed": fixed,
        "broken": broken,
        "still_failing": still_failing,
        "still_passing_count": len(still_passing),
        "before": result_summary(baseline),
        "after": result_summary(candidate),
    }
