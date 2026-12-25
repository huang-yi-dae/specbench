"""Benchmark runner for SGLang speculative decoding (ON vs OFF) with offline mock mode."""

from __future__ import annotations

import json
import time
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from specbench.workloads import WorkloadSample


@dataclass(slots=True)
class EvalRunResult:
    """Single-sample execution result for baseline or speculative decoding."""

    sample_id: str
    category: str
    spec_enabled: bool
    output_text: str
    output_tokens: int
    e2e_latency_ms: float
    ttft_ms: Optional[float]
    tpot_ms: float
    mean_accepted_length: Optional[float] = None  # None when spec_enabled=False
    draft_verify_steps: Optional[int] = None


@dataclass(slots=True)
class BenchSummary:
    """Category-level comparison between baseline (spec OFF) and speculative (spec ON)."""

    category: str
    num_samples: int
    baseline_avg_e2e_ms: float
    spec_avg_e2e_ms: float
    speedup: float
    baseline_avg_tpot_ms: float
    spec_avg_tpot_ms: float
    mean_accepted_length: float


class SGLangSpecRunner:
    """HTTP runner targeting SGLang ``/generate`` to capture spec accept length & latency."""

    def __init__(self, base_url: str = "http://127.0.0.1:30000", timeout_s: float = 180.0) -> None:
        self.endpoint = base_url.rstrip("/") + "/generate"
        self.timeout_s = timeout_s

    def run_sample(self, sample: WorkloadSample, *, spec_enabled: bool) -> EvalRunResult:
        t0 = time.perf_counter() * 1000.0
        payload = {
            "text": sample.prompt,
            "sampling_params": {
                "max_new_tokens": sample.max_new_tokens,
                "temperature": 0.0,
            },
        }
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        t1 = time.perf_counter() * 1000.0

        meta = body.get("meta_info", {})
        out_text = str(body.get("text", ""))
        out_tokens = max(1, int(meta.get("completion_tokens", 1)))
        e2e = (
            float(meta["e2e_latency"]) * 1000.0
            if meta.get("e2e_latency") is not None
            else max(0.1, t1 - t0)
        )
        # Non-streaming /generate does not expose TTFT; use streaming mode for real TTFT.
        ttft: Optional[float] = None
        tpot = max(0.01, e2e / out_tokens)
        raw_accept = meta.get("spec_accept_length")
        raw_verify = meta.get("spec_verify_ct")
        accept_val = float(raw_accept) if raw_accept is not None else 0.0
        verify_val = int(raw_verify) if raw_verify is not None else 0
        accept_len = accept_val if (spec_enabled and accept_val > 0.0) else None
        verify_steps = verify_val if (spec_enabled and verify_val > 0) else None
        return EvalRunResult(
            sample_id=sample.sample_id,
            category=sample.category,
            spec_enabled=spec_enabled,
            output_text=out_text,
            output_tokens=out_tokens,
            e2e_latency_ms=e2e,
            ttft_ms=ttft,
            tpot_ms=tpot,
            mean_accepted_length=accept_len,
            draft_verify_steps=verify_steps,
        )


def run_mock_benchmark(
    samples: Sequence[WorkloadSample],
    *,
    category_accept_lengths: Optional[Dict[str, float]] = None,
    base_tpot_ms: float = 18.0,
    draft_step_overhead_ratio: float = 0.22,
) -> tuple[List[EvalRunResult], List[EvalRunResult]]:
    """Run an offline deterministic baseline vs speculative simulation for local testing.

    Default acceptance lengths reflect typical real-world behavior of a generic draft:
    - ``code_agent``: highest acceptance (~3.8 tokens/step) due to structured syntax & JSON.
    - ``long_thinking``: moderate acceptance (~2.7 tokens/step) due to repetitive CoT phrasing.
    - ``zh_chat``: lower acceptance (~1.8 tokens/step) when using an English-heavy generic draft.
    """
    tau_map = category_accept_lengths or {
        "zh_chat": 1.8,
        "code_agent": 3.8,
        "long_thinking": 2.7,
    }
    base_runs: List[EvalRunResult] = []
    spec_runs: List[EvalRunResult] = []

    for s in samples:
        out_toks = min(s.max_new_tokens, 160 if s.category == "long_thinking" else 80)
        answer_text = f"Final result: {s.expected_answer or 'ok'}"
        ttft = 35.0
        base_e2e = ttft + base_tpot_ms * out_toks

        tau = max(1.0, float(tau_map.get(s.category, 2.0)))
        verify_steps = max(1, int(round(out_toks / tau)))
        # Speculative step costs slightly more than 1 target step due to draft+verify overhead
        spec_step_ms = base_tpot_ms * (1.0 + draft_step_overhead_ratio)
        spec_e2e = ttft + spec_step_ms * verify_steps
        spec_tpot = (spec_e2e - ttft) / max(1, out_toks)

        base_runs.append(
            EvalRunResult(
                sample_id=s.sample_id,
                category=s.category,
                spec_enabled=False,
                output_text=answer_text,
                output_tokens=out_toks,
                e2e_latency_ms=base_e2e,
                ttft_ms=ttft,
                tpot_ms=base_tpot_ms,
                mean_accepted_length=None,
                draft_verify_steps=None,
            )
        )
        spec_runs.append(
            EvalRunResult(
                sample_id=s.sample_id,
                category=s.category,
                spec_enabled=True,
                output_text=answer_text,
                output_tokens=out_toks,
                e2e_latency_ms=spec_e2e,
                ttft_ms=ttft,
                tpot_ms=spec_tpot,
                mean_accepted_length=tau,
                draft_verify_steps=verify_steps,
            )
        )

    return base_runs, spec_runs


def summarize_runs(
    baseline_runs: Sequence[EvalRunResult],
    spec_runs: Sequence[EvalRunResult],
) -> List[BenchSummary]:
    """Aggregate latency, speedup, and mean accepted length by workload category."""
    base_by_cat: Dict[str, List[EvalRunResult]] = {}
    spec_by_cat: Dict[str, List[EvalRunResult]] = {}
    for r in baseline_runs:
        base_by_cat.setdefault(r.category, []).append(r)
    for r in spec_runs:
        spec_by_cat.setdefault(r.category, []).append(r)

    summaries: List[BenchSummary] = []
    for cat in sorted(set(base_by_cat.keys()) & set(spec_by_cat.keys())):
        b_list = base_by_cat[cat]
        s_list = spec_by_cat[cat]
        b_e2e = sum(r.e2e_latency_ms for r in b_list) / len(b_list)
        s_e2e = sum(r.e2e_latency_ms for r in s_list) / len(s_list)
        b_tpot = sum(r.tpot_ms for r in b_list) / len(b_list)
        s_tpot = sum(r.tpot_ms for r in s_list) / len(s_list)
        taus = [r.mean_accepted_length for r in s_list if r.mean_accepted_length is not None]
        avg_tau = sum(taus) / len(taus) if taus else 1.0
        summaries.append(
            BenchSummary(
                category=cat,
                num_samples=min(len(b_list), len(s_list)),
                baseline_avg_e2e_ms=b_e2e,
                spec_avg_e2e_ms=s_e2e,
                speedup=b_e2e / s_e2e if s_e2e > 0 else 1.0,
                baseline_avg_tpot_ms=b_tpot,
                spec_avg_tpot_ms=s_tpot,
                mean_accepted_length=avg_tau,
            )
        )
    return summaries
