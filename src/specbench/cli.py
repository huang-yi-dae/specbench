"""CLI for specbench (AIHT 2027 Track 2.2 prototype)."""

from __future__ import annotations

import argparse
import sys
from typing import List, Optional

from specbench.adaptive import recommend_adaptive_config
from specbench.runner import SGLangSpecRunner, run_mock_benchmark, summarize_runs
from specbench.verify import verify_accuracy_invariance
from specbench.workloads import (
    build_starter_workloads,
    load_workloads_jsonl,
    save_workloads_jsonl,
)


def _cmd_export(args: argparse.Namespace) -> int:
    samples = build_starter_workloads()
    save_workloads_jsonl(samples, args.out)
    print(f"Exported {len(samples)} starter workload samples -> {args.out}")
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    samples = load_workloads_jsonl(args.workloads) if args.workloads else build_starter_workloads()
    if args.mock:
        base_runs, spec_runs = run_mock_benchmark(samples)
    else:
        base_runner = SGLangSpecRunner(args.baseline_url)
        spec_runner = SGLangSpecRunner(args.spec_url)
        base_runs = [base_runner.run_sample(s, spec_enabled=False) for s in samples]
        spec_runs = [spec_runner.run_sample(s, spec_enabled=True) for s in samples]

    inv = verify_accuracy_invariance(samples, base_runs, spec_runs)
    summaries = summarize_runs(base_runs, spec_runs)
    recs = recommend_adaptive_config(
        summaries,
        training_gpu_hours=args.training_gpu_hours,
        daily_serving_gpu_hours=args.daily_serving_gpu_hours,
    )

    print(
        f"Accuracy Invariance: {'PASS' if inv.invariant else 'FAIL'} "
        f"(baseline={inv.baseline_accuracy * 100:.1f}%, spec={inv.spec_accuracy * 100:.1f}%, "
        f"delta={inv.accuracy_delta_pp:.2f}pp)"
    )
    print(
        f"\n{'Category':<15} {'Tau':>6} {'Speedup':>8} {'Adaptive(steps/k/tok)':>22} {'TrainDraft?':>12}"
    )
    print("-" * 68)
    for rec in recs:
        c = rec.config
        cfg_str = (
            f"ON ({c.speculative_num_steps}/{c.speculative_eagle_topk}/{c.speculative_num_draft_tokens})"
            if c.enable_spec
            else "OFF"
        )
        print(
            f"{rec.category:<15} {rec.mean_accepted_length:>6.2f} "
            f"{rec.observed_speedup:>7.2f}x {cfg_str:>22} "
            f"{'YES' if rec.training_roi.worth_training else 'NO':>12}"
        )
    print("\nROI Notes:")
    for rec in recs:
        print(f"  - [{rec.category}] {rec.training_roi.rationale}")
    return 0 if inv.invariant else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="specbench",
        description="SpecForge multi-workload benchmark, accuracy verifier, and adaptive config analyzer",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_exp = sub.add_parser("export-workloads", help="Export 3-class starter workload JSONL")
    p_exp.add_argument("--out", required=True, help="Output JSONL path")
    p_exp.set_defaults(func=_cmd_export)

    p_bench = sub.add_parser("bench", help="Run baseline vs speculative benchmark + ROI analysis")
    p_bench.add_argument("--workloads", default=None, help="Optional JSONL workloads path")
    p_bench.add_argument("--mock", action="store_true", help="Run offline mock benchmark")
    p_bench.add_argument("--baseline-url", default="http://127.0.0.1:30000")
    p_bench.add_argument("--spec-url", default="http://127.0.0.1:30001")
    p_bench.add_argument("--training-gpu-hours", type=float, default=24.0)
    p_bench.add_argument("--daily-serving-gpu-hours", type=float, default=48.0)
    p_bench.set_defaults(func=_cmd_bench)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
