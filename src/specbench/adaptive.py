"""Adaptive speculative decoding config recommender & draft-training ROI analyzer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence

from specbench.runner import BenchSummary


@dataclass(slots=True)
class AdaptiveSpecConfig:
    """SGLang speculative decoding parameters tuned per workload class."""

    enable_spec: bool
    speculative_num_steps: int
    speculative_eagle_topk: int
    speculative_num_draft_tokens: int


@dataclass(slots=True)
class DraftTrainingROI:
    """Quantitative answer to 'when is it worth training a dedicated SpecForge draft?'."""

    category: str
    current_speedup: float
    projected_speedup: float
    training_gpu_hours: float
    daily_serving_gpu_hours: float
    daily_gpu_hours_saved: float
    payback_days: float
    worth_training: bool
    rationale: str


@dataclass(slots=True)
class WorkloadRecommendation:
    category: str
    mean_accepted_length: float
    observed_speedup: float
    config: AdaptiveSpecConfig
    training_roi: DraftTrainingROI


_DEFAULT_PROJECTED_DEDICATED_TAU = {
    "zh_chat": 2.8,
    "long_thinking": 3.4,
    "code_agent": 4.0,
}


def evaluate_draft_training_roi(
    summary: BenchSummary,
    *,
    projected_dedicated_tau: float | None = None,
    draft_step_overhead_ratio: float = 0.22,
    training_gpu_hours: float = 24.0,
    daily_serving_gpu_hours: float = 48.0,
    max_payback_days: float = 7.0,
) -> DraftTrainingROI:
    """Compute break-even payback period for training a dedicated SpecForge draft.

    Uses decode-phase TPOT speedup (separating TTFT from decode) so short-output
    workloads are not overestimated by mixing E2E and pure-decode speedups.
    ``daily_serving_gpu_hours`` is the current daily serving GPU-hours under the
    generic draft.
    """
    target_tau = (
        projected_dedicated_tau
        if projected_dedicated_tau is not None
        else _DEFAULT_PROJECTED_DEDICATED_TAU.get(summary.category, 3.0)
    )
    decode_cur_speedup = (
        summary.baseline_avg_tpot_ms / summary.spec_avg_tpot_ms
        if summary.spec_avg_tpot_ms > 0
        else max(1.0, summary.speedup)
    )
    decode_cur_speedup = max(1.0, decode_cur_speedup)
    proj_speedup = max(
        decode_cur_speedup, target_tau / (1.0 + draft_step_overhead_ratio)
    )
    # Fractional reduction in daily decode serving GPU-hours: 1 - cur / proj
    saved_fraction = max(0.0, 1.0 - (decode_cur_speedup / proj_speedup))
    daily_saved = daily_serving_gpu_hours * saved_fraction
    payback = training_gpu_hours / daily_saved if daily_saved > 1e-6 else float("inf")
    worth = payback <= max_payback_days and (proj_speedup - decode_cur_speedup) >= 0.25

    if worth:
        rationale = (
            f"Generic draft underperforms on {summary.category} (tau={summary.mean_accepted_length:.2f}, "
            f"decode_speedup={decode_cur_speedup:.2f}x -> proj={proj_speedup:.2f}x); "
            f"dedicated SpecForge draft pays back in {payback:.1f} days."
        )
    elif summary.mean_accepted_length >= 3.2:
        rationale = (
            f"Generic draft already achieves strong acceptance on {summary.category} "
            f"(tau={summary.mean_accepted_length:.2f}); reuse generic draft with deeper lookahead."
        )
    else:
        rationale = (
            f"Marginal serving volume or speedup gain (payback={payback:.1f}d > {max_payback_days:.0f}d); "
            f"tune adaptive depth before committing to dedicated draft training."
        )

    return DraftTrainingROI(
        category=summary.category,
        current_speedup=decode_cur_speedup,
        projected_speedup=proj_speedup,
        training_gpu_hours=training_gpu_hours,
        daily_serving_gpu_hours=daily_serving_gpu_hours,
        daily_gpu_hours_saved=daily_saved,
        payback_days=payback,
        worth_training=worth,
        rationale=rationale,
    )


def recommend_adaptive_config(
    summaries: Sequence[BenchSummary],
    *,
    training_gpu_hours: float = 24.0,
    daily_serving_gpu_hours: float = 48.0,
) -> List[WorkloadRecommendation]:
    """Recommend SGLang speculative parameters and training ROI for each workload category."""
    recs: List[WorkloadRecommendation] = []
    for s in summaries:
        tau = s.mean_accepted_length
        if s.speedup < 1.05 or tau < 1.3:
            cfg = AdaptiveSpecConfig(
                enable_spec=False,
                speculative_num_steps=0,
                speculative_eagle_topk=0,
                speculative_num_draft_tokens=0,
            )
        elif tau < 2.3:
            # Conservative tree depth to avoid wasted verification compute
            cfg = AdaptiveSpecConfig(
                enable_spec=True,
                speculative_num_steps=3,
                speculative_eagle_topk=2,
                speculative_num_draft_tokens=6,
            )
        elif tau < 3.3:
            cfg = AdaptiveSpecConfig(
                enable_spec=True,
                speculative_num_steps=5,
                speculative_eagle_topk=4,
                speculative_num_draft_tokens=8,
            )
        else:
            # High-acceptance workload (e.g., code/agent): aggressive lookahead
            cfg = AdaptiveSpecConfig(
                enable_spec=True,
                speculative_num_steps=7,
                speculative_eagle_topk=4,
                speculative_num_draft_tokens=16,
            )

        roi = evaluate_draft_training_roi(
            s,
            training_gpu_hours=training_gpu_hours,
            daily_serving_gpu_hours=daily_serving_gpu_hours,
        )
        recs.append(
            WorkloadRecommendation(
                category=s.category,
                mean_accepted_length=tau,
                observed_speedup=s.speedup,
                config=cfg,
                training_roi=roi,
            )
        )
    return recs
