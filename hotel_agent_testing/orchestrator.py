"""Orchestrator for the autonomous hotel-receptionist QA framework."""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

from hotel_agent_testing.agents.code_debugger import CodeDebugger
from hotel_agent_testing.agents.customer_simulator import CustomerSimulator
from hotel_agent_testing.agents.llm_client import LLMClient
from hotel_agent_testing.agents.qa_breaker import QABreaker
from hotel_agent_testing.agents.regression_tester import RegressionTester
from hotel_agent_testing.receptionist.adapter import HotelAgentAdapter, ReceptionistUnavailable
from hotel_agent_testing.test_runner.suite import (
    compare_results,
    load_results,
    result_summary,
    run_suite,
    save_results,
)


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "hotel_agent_testing"
RESULTS = BASE / "results"
TRANSCRIPTS = RESULTS / "transcripts"
REPORTS = BASE / "reports"


def _json_write(path: Path | str, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _progress(result: Dict[str, Any]) -> None:
    marker = "PASS" if result.get("status") == "passed" else "FAIL"
    print(
        f"[{marker}] {result.get('scenario_id')} {result.get('name')} "
        f"({float(result.get('duration_ms') or 0) / 1000:.2f}s)"
        + ("" if marker == "PASS" else f" :: {(result.get('failures') or [''])[0][:140]}"),
        flush=True,
    )


def _load_scenarios(args) -> List[Any]:
    simulator = CustomerSimulator()
    scenarios = simulator.load_scenarios()
    selected = simulator.select(
        scenarios,
        ids=getattr(args, "ids", None),
        categories=getattr(args, "categories", None),
        exclude_tags=getattr(args, "exclude_tags", None),
        include_tags=getattr(args, "include_tags", None),
        limit=getattr(args, "limit", None),
    )
    return selected


def run_baseline(args) -> Dict[str, Any]:
    adapter = HotelAgentAdapter()
    adapter.ensure_available()
    simulator = CustomerSimulator()
    scenarios = _load_scenarios(args)
    workers = max(1, int(args.workers))
    fetch_pcm = not args.no_pcm
    voice_checks = not args.no_voice
    print(f"Running {len(scenarios)} scenarios (workers={workers}, voice={voice_checks}, pcm={fetch_pcm})", flush=True)
    print(simulator.summary(scenarios), flush=True)
    before_health = adapter.health()
    before_config = _safe(adapter.get_config)
    before_cache = _safe(adapter.get_cache_stats)

    results: List[Dict[str, Any]] = []
    if args.voice_serial and workers > 1:
        non_voice = [s for s in scenarios if s.category != "voice"]
        voice = [s for s in scenarios if s.category == "voice"]
        print(f"Phase A: {len(non_voice)} non-voice scenarios", flush=True)
        results.extend(
            run_suite(
                adapter,
                non_voice,
                workers=workers,
                fetch_pcm=fetch_pcm,
                run_voice_checks=voice_checks,
                progress=_progress,
            )
        )
        print(f"Phase B: {len(voice)} voice scenarios serially", flush=True)
        results.extend(
            run_suite(
                adapter,
                voice,
                workers=1,
                fetch_pcm=fetch_pcm,
                run_voice_checks=voice_checks,
                progress=_progress,
            )
        )
    else:
        results = run_suite(
            adapter,
            scenarios,
            workers=workers,
            fetch_pcm=fetch_pcm,
            run_voice_checks=voice_checks,
            progress=_progress,
        )
    after_health = adapter.health()
    after_config = _safe(adapter.get_config)
    after_cache = _safe(adapter.get_cache_stats)
    summary = save_results(
        results,
        results_path=args.output,
        transcripts_dir=args.transcripts_dir,
        meta={
            "kind": "baseline",
            "workers": workers,
            "fetch_pcm": fetch_pcm,
            "run_voice_checks": voice_checks,
            "persona_source": "customer_simulator",
            "before_health": before_health,
            "before_config": before_config,
            "before_cache_stats": before_cache,
            "after_health": after_health,
            "after_config": after_config,
            "after_cache_stats": after_cache,
        },
    )
    print(json.dumps(summary, indent=2), flush=True)
    adapter.close()
    return summary


def run_triage(args) -> Dict[str, Any]:
    results = load_results(args.results)
    llm = LLMClient()
    analysis = QABreaker(llm=llm).analyze(results)
    debug_plan = CodeDebugger(llm=llm).plan(analysis)
    _json_write(args.failure_report, analysis)
    _json_write(args.debug_plan, debug_plan)
    markdown = render_triage_markdown(analysis, debug_plan)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(markdown, encoding="utf-8")
    print(json.dumps(analysis["summary"], indent=2), flush=True)
    print(f"Triage written to {args.report}", flush=True)
    return {"analysis": analysis, "debug_plan": debug_plan}


def render_triage_markdown(analysis: Dict[str, Any], debug_plan: Dict[str, Any]) -> str:
    summary = analysis.get("summary") or {}
    lines = [
        "# Baseline Triage",
        "",
        "## Summary",
        f"- Total scenarios: {summary.get('total_scenarios')}",
        f"- Passed: {summary.get('passed')}",
        f"- Failed: {summary.get('failed')}",
        f"- Failure assertions: {summary.get('total_failure_assertions')}",
        f"- Failed by category: `{json.dumps(summary.get('failed_by_category', {}), ensure_ascii=False)}`",
        f"- LLM advisory available: {analysis.get('llm_available')}",
        "",
        "## Prioritized Findings",
        "",
    ]
    for finding in analysis.get("findings") or []:
        lines.extend(
            [
                f"### {finding['id']} [{finding['severity']}] {finding['area']}",
                f"- Root cause: {finding['root_cause']}",
                f"- Affected ({len(finding['affected_scenarios'])}): "
                + ", ".join(finding["affected_scenarios"][:20]),
                f"- Likely files: " + ", ".join(f"`{f}`" for f in finding["likely_files"]),
                f"- Suggested fix: {finding['suggested_fix']}",
                f"- Assertions: {finding['failure_count']} (`{json.dumps(finding['failure_kinds'], ensure_ascii=False)}`)",
                "- Samples:",
            ]
        )
        for sample in finding.get("sample_failures", []):
            lines.append(f"  - `{sample['scenario_id']}`: {sample['failure']}")
        lines.append("")
    lines.extend(["## Source Debug Plan", ""])
    for item in debug_plan.get("findings") or []:
        lines.append(
            f"- {item.get('finding_id')} `{item.get('area')}` -> "
            + ", ".join(f"`{h.get('file')}:{h.get('line')}`" for h in (item.get("source_hits") or [])[:4])
        )
    lines.append("")
    return "\n".join(lines)


def run_regression(args) -> Dict[str, Any]:
    adapter = HotelAgentAdapter()
    adapter.ensure_available()
    scenarios = _load_scenarios(args)
    tester = RegressionTester(adapter)
    print(f"Regression: running {len(scenarios)} scenarios", flush=True)
    payload = tester.run_suite(
        scenarios,
        results_path=args.output,
        transcripts_dir=args.transcripts_dir,
        workers=args.workers,
        fetch_pcm=not args.no_pcm,
        run_voice_checks=not args.no_voice,
        progress=_progress,
    )
    candidate = payload["results"]
    baseline = load_results(args.baseline) if args.baseline and Path(args.baseline).exists() else []
    comparison = tester.compare(baseline, candidate, report_path=args.comparison) if baseline else {
        "after": result_summary(candidate)
    }
    pytest_result = tester.run_pytest(timeout=args.pytest_timeout) if not args.skip_pytest else None
    if pytest_result is not None:
        _json_write(args.pytest_output, pytest_result)
        comparison["pytest"] = pytest_result
        _json_write(args.comparison, comparison)
    after_cache = _safe(adapter.get_cache_stats)
    comparison["after_cache_stats"] = after_cache
    _json_write(args.comparison, comparison)
    markdown = render_regression_markdown(comparison)
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text(markdown, encoding="utf-8")
    print(json.dumps({k: v for k, v in comparison.items() if k != "pytest"}, indent=2, default=str), flush=True)
    adapter.close()
    return comparison


def render_regression_markdown(comparison: Dict[str, Any]) -> str:
    before = comparison.get("before") or {}
    after = comparison.get("after") or {}
    lines = [
        "# Regression Report",
        "",
        f"- Before: {before.get('passed')}/{before.get('total')} passed",
        f"- After: {after.get('passed')}/{after.get('total')} passed",
        f"- Fixed scenarios ({len(comparison.get('fixed') or [])}): "
        + ", ".join(comparison.get("fixed") or []),
        f"- Broken scenarios ({len(comparison.get('broken') or [])}): "
        + ", ".join(comparison.get("broken") or []),
        f"- Still failing ({len(comparison.get('still_failing') or [])}): "
        + ", ".join(comparison.get("still_failing") or []),
        f"- Cache stats: `{json.dumps(comparison.get('after_cache_stats', {}), ensure_ascii=False)}`",
    ]
    pytest_result = comparison.get("pytest")
    if pytest_result:
        lines.extend(
            [
                "",
                "## Pytest",
                f"- Command: `{pytest_result.get('cmd')}`",
                f"- OK: {pytest_result.get('ok')} (rc={pytest_result.get('returncode')}, {pytest_result.get('duration_s')}s)",
                "```",
                (pytest_result.get("stdout_tail") or "")[-2000:],
                "```",
            ]
        )
    return "\n".join(lines) + "\n"


def run_stress(args) -> Dict[str, Any]:
    adapter = HotelAgentAdapter()
    adapter.ensure_available()
    checks: List[Dict[str, Any]] = []
    base = adapter.base_url

    def add(name: str, passed: bool, expected: Any, actual: Any) -> None:
        checks.append(
            {
                "name": name,
                "passed": bool(passed),
                "expected": expected,
                "actual": actual,
            }
        )

    def raw(method: str, path: str, **kwargs):
        import requests

        try:
            resp = requests.request(method, base + path, timeout=kwargs.pop("timeout", 30), **kwargs)
            try:
                body = resp.json()
            except Exception:
                body = {"bytes": len(resp.content), "content_type": resp.headers.get("Content-Type")}
            return {"status": resp.status_code, "body": body}
        except Exception as exc:
            return {"status": 0, "error": f"{type(exc).__name__}: {exc}"}

    # API validation and lifecycle checks.
    start = raw("POST", "/hotel-agent/session/start", json={"language": "en"})
    sid = (start.get("body") or {}).get("session_id") if isinstance(start.get("body"), dict) else None
    add("stress.start_session", start.get("status") == 200 and bool(sid), "200 + session_id", start)

    invalid_payloads = [
        ("empty_message", {"message": ""}),
        ("whitespace_message", {"message": "   "}),
        ("too_long_message", {"message": "x" * 2001}),
        ("bad_language_payload", {"message": "hello", "language": "xx"}),
        ("non_string_message", {"message": 12345}),
    ]
    for name, payload in invalid_payloads:
        result = raw("POST", f"/hotel-agent/session/{sid}/say", json=payload)
        if name == "bad_language_payload":
            add(
                f"stress.{name}",
                result.get("status") == 200,
                "normalizes unsupported language cleanly (200)",
                {"status": result.get("status"), "language": (result.get("body") or {}).get("language") if isinstance(result.get("body"), dict) else None},
            )
        else:
            add(
                f"stress.{name}",
                result.get("status") == 400,
                "400 validation error",
                result,
            )

    unknown = raw("POST", "/hotel-agent/session/does-not-exist/say", json={"message": "hello"})
    add("stress.unknown_session_404", unknown.get("status") == 404, 404, unknown)

    end_first = raw("DELETE", f"/hotel-agent/session/{sid}")
    add(
        "stress.end_session",
        end_first.get("status") == 200 and bool((end_first.get("body") or {}).get("ended")),
        "200 ended=true",
        end_first,
    )
    end_again = raw("DELETE", f"/hotel-agent/session/{sid}")
    add("stress.end_unknown_session_404", end_again.get("status") == 404, 404, end_again)

    bad_compose = [
        ("empty_segments", {"segments": [], "language": "en"}),
        ("too_many_segments", {"segments": ["hi"] * 25, "language": "en"}),
        ("bad_speaker", {"segments": ["hello"], "language": "en", "speaker": "Nobody"}),
        ("empty_text_segments", {"segments": ["  "], "language": "en"}),
    ]
    for name, payload in bad_compose:
        result = raw("POST", "/speech/compose", json=payload)
        add(f"stress.compose_{name}", result.get("status") == 400, 400, result)

    missing_pcm = raw("GET", "/speech/" + "f" * 64 + ".pcm")
    add("stress.missing_pcm_404", missing_pcm.get("status") == 404, 404, missing_pcm)

    bad_lang_start = raw("POST", "/hotel-agent/session/start", json={"language": "fr"})
    add(
        "stress.start_unsupported_language",
        bad_lang_start.get("status") in (200, 400),
        "200 normalized or 400 clean rejection",
        bad_lang_start,
    )
    if bad_lang_start.get("status") == 200 and isinstance(bad_lang_start.get("body"), dict):
        new_sid = bad_lang_start["body"].get("session_id")
        if new_sid:
            raw("DELETE", f"/hotel-agent/session/{new_sid}")

    # Long valid boundary message.
    start_long = raw("POST", "/hotel-agent/session/start", json={"language": "en"})
    long_sid = (start_long.get("body") or {}).get("session_id") if isinstance(start_long.get("body"), dict) else None
    if long_sid:
        boundary = raw(
            "POST",
            f"/hotel-agent/session/{long_sid}/say",
            json={"message": "a" * 1500, "language": "en"},
            timeout=60,
        )
        add("stress.long_valid_message", boundary.get("status") == 200, 200, boundary)
        raw("DELETE", f"/hotel-agent/session/{long_sid}")

    # Concurrent sessions: isolated bookings, unique ids, correct confirmations.
    concurrency = int(args.concurrency)
    def one_session(index: int) -> Dict[str, Any]:
        a = HotelAgentAdapter()
        try:
            handle = a.start_session(language="en")
            message = (
                f"I want to book a Deluxe room for 2 guests "
                f"from 26 December to 28 December."
            )
            turn = a.say(handle.session_id, message, language="en")
            a.end_session(handle.session_id)
            return {
                "index": index,
                "status": turn.http_status,
                "sound": "booking is confirmed" in turn.response_text.lower(),
                "session_id": handle.session_id,
                "intent": turn.intent,
                "slots": turn.state.get("slots") if isinstance(turn.state, dict) else {},
            }
        except Exception as exc:
            return {"index": index, "error": f"{type(exc).__name__}: {exc}"}
        finally:
            a.close()

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(one_session, i) for i in range(concurrency)]
        concurrent_results = [f.result() for f in as_completed(futures)]
    session_ids = [r.get("session_id") for r in concurrent_results if r.get("session_id")]
    add(
        "stress.concurrent_unique_sessions",
        len(session_ids) == concurrency and len(set(session_ids)) == concurrency,
        f"{concurrency} unique session ids",
        len(set(session_ids)),
    )
    add(
        "stress.concurrent_all_http_200",
        all(r.get("status") == 200 for r in concurrent_results),
        "all 200",
        [r.get("status") or r.get("error") for r in concurrent_results],
    )
    add(
        "stress.concurrent_isolated_state",
        all(
            r.get("sound") and (r.get("slots") or {}).get("guest_count") == 2
            and (r.get("slots") or {}).get("room_type") == "Deluxe"
            for r in concurrent_results
        ),
        "every session confirms its own Deluxe/2-guest booking",
        concurrent_results,
    )

    cache_stats = _safe(adapter.get_cache_stats)
    config = _safe(adapter.get_config)
    add(
        "stress.cache_intact",
        isinstance(cache_stats, dict) and bool(cache_stats.get("entries")),
        "non-empty pre-rendered cache",
        cache_stats,
    )
    add(
        "stress.config_debug_enabled",
        isinstance(config, dict) and bool(config.get("debug_logging_enabled", config.get("debug_enabled", True))),
        "debug enabled",
        {
            "debug_logging_enabled": config.get("debug_logging_enabled") if isinstance(config, dict) else None,
            "debug_enabled": config.get("debug_enabled") if isinstance(config, dict) else None,
        },
    )
    passed = all(c["passed"] for c in checks)
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "concurrency": concurrency,
        "passed": passed,
        "checks": checks,
        "cache_stats": cache_stats,
    }
    _json_write(args.output, payload)
    lines = [
        "# Stress & Concurrency Report",
        "",
        f"- Concurrency: {concurrency}",
        f"- All checks passed: {passed}",
        f"- Checks: {sum(1 for c in checks if c['passed'])}/{len(checks)}",
        "",
        "| Check | Result | Expected | Actual |",
        "| --- | --- | --- | --- |",
    ]
    for check in checks:
        actual = json.dumps(check["actual"], ensure_ascii=False)[:240].replace("|", "\\|")
        expected = json.dumps(check["expected"], ensure_ascii=False)[:120].replace("|", "\\|")
        lines.append(
            f"| {check['name']} | {'PASS' if check['passed'] else 'FAIL'} | {expected} | {actual} |"
        )
    Path(args.report).parent.mkdir(parents=True, exist_ok=True)
    Path(args.report).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"passed": passed, "checks": len(checks)}, indent=2), flush=True)
    adapter.close()
    return payload


def _safe(fn, default: Any = None):
    try:
        return fn()
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Hotel receptionist autonomous QA framework")
    sub = parser.add_subparsers(dest="command", required=True)

    baseline = sub.add_parser("baseline", help="Run the baseline deterministic scenario suite")
    baseline.add_argument("--workers", type=int, default=4)
    baseline.add_argument("--no-pcm", action="store_true")
    baseline.add_argument("--no-voice", action="store_true")
    baseline.add_argument("--voice-serial", action="store_true", default=True)
    baseline.add_argument("--ids", nargs="*")
    baseline.add_argument("--categories", nargs="*")
    baseline.add_argument("--exclude-tags", nargs="*")
    baseline.add_argument("--include-tags", nargs="*")
    baseline.add_argument("--limit", type=int)
    baseline.add_argument("--output", default=str(RESULTS / "baseline_results.json"))
    baseline.add_argument("--transcripts-dir", default=str(TRANSCRIPTS))
    baseline.set_defaults(func=run_baseline)

    triage = sub.add_parser("triage", help="Analyze baseline results into prioritized findings")
    triage.add_argument("--results", default=str(RESULTS / "baseline_results.json"))
    triage.add_argument("--failure-report", default=str(RESULTS / "failure_report.json"))
    triage.add_argument("--debug-plan", default=str(RESULTS / "debug_plan.json"))
    triage.add_argument("--report", default=str(REPORTS / "baseline_triage.md"))
    triage.set_defaults(func=run_triage)

    regression = sub.add_parser("regression", help="Run regression suite and compare with baseline")
    regression.add_argument("--baseline", default=str(RESULTS / "baseline_results.json"))
    regression.add_argument("--ids", nargs="*")
    regression.add_argument("--categories", nargs="*")
    regression.add_argument("--exclude-tags", nargs="*")
    regression.add_argument("--include-tags", nargs="*")
    regression.add_argument("--limit", type=int)
    regression.add_argument("--workers", type=int, default=4)
    regression.add_argument("--no-pcm", action="store_true")
    regression.add_argument("--no-voice", action="store_true")
    regression.add_argument("--skip-pytest", action="store_true")
    regression.add_argument("--pytest-timeout", type=float, default=300.0)
    regression.add_argument("--pytest-output", default=str(RESULTS / "pytest_results.json"))
    regression.add_argument("--output", default=str(RESULTS / "regression_results.json"))
    regression.add_argument("--transcripts-dir", default=str(RESULTS / "regression_transcripts"))
    regression.add_argument("--comparison", default=str(RESULTS / "regression_comparison.json"))
    regression.add_argument("--report", default=str(REPORTS / "regression_report.md"))
    regression.set_defaults(func=run_regression)

    stress = sub.add_parser("stress", help="Run API validation, lifecycle, and concurrency stress checks")
    stress.add_argument("--concurrency", type=int, default=6)
    stress.add_argument("--output", default=str(RESULTS / "stress_results.json"))
    stress.add_argument("--report", default=str(REPORTS / "stress_report.md"))
    stress.set_defaults(func=run_stress)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except ReceptionistUnavailable as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
