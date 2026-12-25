"""Tests for specbench workloads, mock runner, accuracy verifier, adaptive recommender, and CLI."""

from pathlib import Path

from specbench.adaptive import recommend_adaptive_config
from specbench.cli import main as cli_main
from specbench.runner import EvalRunResult, run_mock_benchmark, summarize_runs
from specbench.verify import verify_accuracy_invariance
from specbench.workloads import (
    WORKLOAD_CATEGORIES,
    build_starter_workloads,
    load_workloads_jsonl,
    save_workloads_jsonl,
)


def test_starter_workloads_cover_all_three_categories(tmp_path: Path) -> None:
    samples = build_starter_workloads()
    cats = {s.category for s in samples}
    assert cats == set(WORKLOAD_CATEGORIES)

    out = tmp_path / "w.jsonl"
    save_workloads_jsonl(samples, out)
    reloaded = load_workloads_jsonl(out)
    assert reloaded == samples


def test_accuracy_invariance_pass_and_detect_regression() -> None:
    samples = build_starter_workloads()
    base_runs, spec_runs = run_mock_benchmark(samples)

    ok_report = verify_accuracy_invariance(samples, base_runs, spec_runs)
    assert ok_report.invariant is True
    assert ok_report.baseline_accuracy == 1.0
    assert ok_report.spec_accuracy == 1.0
    assert ok_report.mismatched_sample_ids == []

    # Corrupt one speculative output -> invariance must fail
    broken_spec = list(spec_runs)
    first = broken_spec[0]
    broken_spec[0] = EvalRunResult(
        sample_id=first.sample_id,
        category=first.category,
        spec_enabled=True,
        output_text="completely wrong answer",
        output_tokens=first.output_tokens,
        e2e_latency_ms=first.e2e_latency_ms,
        ttft_ms=first.ttft_ms,
        tpot_ms=first.tpot_ms,
        mean_accepted_length=first.mean_accepted_length,
        draft_verify_steps=first.draft_verify_steps,
    )
    bad_report = verify_accuracy_invariance(samples, base_runs, broken_spec)
    assert bad_report.invariant is False
    assert first.sample_id in bad_report.mismatched_sample_ids


def test_adaptive_config_and_training_roi() -> None:
    samples = build_starter_workloads()
    base_runs, spec_runs = run_mock_benchmark(
        samples,
        category_accept_lengths={
            "zh_chat": 1.6,        # weak generic draft -> worth dedicated draft training
            "code_agent": 3.9,     # strong generic draft -> reuse generic with deep lookahead
            "long_thinking": 2.7,  # moderate -> medium lookahead
        },
    )
    summaries = summarize_runs(base_runs, spec_runs)
    recs = {r.category: r for r in recommend_adaptive_config(summaries, training_gpu_hours=16.0, daily_serving_gpu_hours=48.0)}

    assert recs["code_agent"].config.speculative_num_steps == 7
    assert recs["code_agent"].training_roi.worth_training is False

    assert recs["zh_chat"].config.speculative_num_steps == 3
    assert recs["zh_chat"].training_roi.worth_training is True


def test_grade_strips_think_blocks_and_handles_boxed_commas() -> None:
    from specbench.verify import grade_output
    from specbench.workloads import WorkloadSample

    num_sample = WorkloadSample("n1", "long_thinking", "q", expected_answer="1480", grader="numeric")
    assert grade_output(num_sample, "<think>intermediate 999</think>\nFinal: \\boxed{1,480}") is True
    assert grade_output(num_sample, "<think>unclosed 1480") is False

    str_sample = WorkloadSample("s1", "zh_chat", "q", expected_answer="西游记", grader="contains")
    assert grade_output(str_sample, "<think>可能是西游记</think>\n红楼梦") is False
    assert grade_output(str_sample, "<think>思考中</think>\n《西游记》") is True


def test_cli_export_and_mock_bench(tmp_path: Path) -> None:
    out = tmp_path / "workloads.jsonl"
    assert cli_main(["export-workloads", "--out", str(out)]) == 0
    assert cli_main(["bench", "--workloads", str(out), "--mock"]) == 0
