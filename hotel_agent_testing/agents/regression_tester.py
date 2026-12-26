"""Regression tester agent: reruns suite, compares results, and runs repo tests."""

from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from hotel_agent_testing.receptionist.adapter import HotelAgentAdapter
from hotel_agent_testing.scenarios.models import Scenario
from hotel_agent_testing.test_runner.suite import (
    compare_results,
    run_suite,
    save_results,
)


ROOT = Path(__file__).resolve().parents[2]


class RegressionTester:
    def __init__(self, adapter: HotelAgentAdapter) -> None:
        self.adapter = adapter

    def run_suite(
        self,
        scenarios: List[Scenario],
        *,
        results_path: Path | str,
        transcripts_dir: Optional[Path | str] = None,
        workers: int = 1,
        fetch_pcm: bool = True,
        run_voice_checks: bool = True,
        progress=None,
    ) -> Dict[str, Any]:
        results = run_suite(
            self.adapter,
            scenarios,
            workers=workers,
            fetch_pcm=fetch_pcm,
            run_voice_checks=run_voice_checks,
            progress=progress,
        )
        save_results(
            results,
            results_path=results_path,
            transcripts_dir=transcripts_dir,
            meta={"kind": "regression"},
        )
        return {"results": results}

    def compare(
        self,
        baseline: List[Dict[str, Any]],
        candidate: List[Dict[str, Any]],
        *,
        report_path: Optional[Path | str] = None,
    ) -> Dict[str, Any]:
        comparison = compare_results(baseline, candidate)
        comparison["cache_stats"] = self._cache_stats()
        if report_path:
            import json

            Path(report_path).write_text(
                json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8"
            )
        return comparison

    def run_pytest(self, timeout: float = 300.0) -> Dict[str, Any]:
        cmd = [
            str(ROOT / "venv" / "bin" / "python"), "-m", "pytest", "-q",
            "tests",
        ]
        t0 = time.time()
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return {
                "cmd": " ".join(cmd),
                "returncode": proc.returncode,
                "ok": proc.returncode == 0,
                "duration_s": round(time.time() - t0, 2),
                "stdout_tail": (proc.stdout or "")[-4000:],
                "stderr_tail": (proc.stderr or "")[-2000:],
            }
        except subprocess.TimeoutExpired:
            return {
                "cmd": " ".join(cmd),
                "returncode": None,
                "ok": False,
                "duration_s": round(time.time() - t0, 2),
                "error": f"pytest timed out after {timeout}s",
            }

    def _cache_stats(self) -> Dict[str, Any]:
        try:
            return self.adapter.get_cache_stats()
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}
