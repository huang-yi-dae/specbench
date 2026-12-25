"""Accuracy invariance verification (speculative decoding ON vs OFF)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Sequence

from specbench.runner import EvalRunResult
from specbench.workloads import WorkloadSample

_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")


def _strip_thinking(text: str) -> str:
    """Strip reasoning blocks (<think>...</think>) so grading only inspects the final answer."""
    close_idx = text.rfind("</think>")
    if close_idx >= 0:
        return text[close_idx + len("</think>") :].strip()
    if "<think>" in text:
        return ""
    return text.strip()


def grade_output(sample: WorkloadSample, output_text: str) -> bool:
    """Grade a single model output against sample.expected_answer."""
    if sample.expected_answer is None:
        return True
    exp = sample.expected_answer.strip()
    out = _strip_thinking(output_text)
    if sample.grader == "exact":
        return out == exp
    if sample.grader == "contains":
        return exp in out
    if sample.grader == "numeric":
        boxed = _BOXED_RE.findall(out)
        target = boxed[-1] if boxed else out
        nums = _NUM_RE.findall(target.replace(",", ""))
        if not nums:
            return False
        try:
            return abs(float(nums[-1]) - float(exp.replace(",", ""))) < 1e-6
        except ValueError:
            return False
    raise ValueError(f"Unknown grader '{sample.grader}'")


@dataclass(slots=True)
class AccuracyInvarianceReport:
    """Verifies that toggling speculative decoding preserves evaluation accuracy."""

    num_samples: int
    baseline_accuracy: float
    spec_accuracy: float
    accuracy_delta_pp: float
    mismatched_sample_ids: List[str]
    invariant: bool


def verify_accuracy_invariance(
    samples: Sequence[WorkloadSample],
    baseline_runs: Sequence[EvalRunResult],
    spec_runs: Sequence[EvalRunResult],
    *,
    max_allowed_delta_pp: float = 0.0,
) -> AccuracyInvarianceReport:
    """Compare baseline vs speculative grading outcomes across matched samples."""
    sample_map: Dict[str, WorkloadSample] = {s.sample_id: s for s in samples}
    base_map: Dict[str, EvalRunResult] = {r.sample_id: r for r in baseline_runs}
    spec_map: Dict[str, EvalRunResult] = {r.sample_id: r for r in spec_runs}

    common_ids = sorted(set(sample_map) & set(base_map) & set(spec_map))
    if not common_ids:
        raise ValueError("No overlapping sample_ids across samples, baseline_runs, and spec_runs")

    base_correct = 0
    spec_correct = 0
    mismatches: List[str] = []

    for sid in common_ids:
        s = sample_map[sid]
        b_ok = grade_output(s, base_map[sid].output_text)
        sp_ok = grade_output(s, spec_map[sid].output_text)
        base_correct += int(b_ok)
        spec_correct += int(sp_ok)
        if b_ok != sp_ok:
            mismatches.append(sid)

    n = len(common_ids)
    b_acc = base_correct / n
    sp_acc = spec_correct / n
    delta_pp = abs(sp_acc - b_acc) * 100.0
    invariant = delta_pp <= max_allowed_delta_pp and (max_allowed_delta_pp > 0 or not mismatches)

    return AccuracyInvarianceReport(
        num_samples=n,
        baseline_accuracy=b_acc,
        spec_accuracy=sp_acc,
        accuracy_delta_pp=delta_pp,
        mismatched_sample_ids=mismatches,
        invariant=invariant,
    )
