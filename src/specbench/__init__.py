"""specbench: Multi-workload evaluation & adaptive config toolkit for SpecForge speculative decoding."""

from specbench.adaptive import (
    AdaptiveSpecConfig,
    DraftTrainingROI,
    WorkloadRecommendation,
    evaluate_draft_training_roi,
    recommend_adaptive_config,
)
from specbench.runner import (
    BenchSummary,
    EvalRunResult,
    SGLangSpecRunner,
    run_mock_benchmark,
    summarize_runs,
)
from specbench.verify import AccuracyInvarianceReport, verify_accuracy_invariance
from specbench.workloads import (
    WORKLOAD_CATEGORIES,
    WorkloadSample,
    build_starter_workloads,
    load_workloads_jsonl,
    save_workloads_jsonl,
)

__all__ = [
    "AccuracyInvarianceReport",
    "AdaptiveSpecConfig",
    "BenchSummary",
    "DraftTrainingROI",
    "EvalRunResult",
    "SGLangSpecRunner",
    "WORKLOAD_CATEGORIES",
    "WorkloadRecommendation",
    "WorkloadSample",
    "build_starter_workloads",
    "evaluate_draft_training_roi",
    "load_workloads_jsonl",
    "recommend_adaptive_config",
    "run_mock_benchmark",
    "save_workloads_jsonl",
    "summarize_runs",
    "verify_accuracy_invariance",
]

__version__ = "0.1.0"
