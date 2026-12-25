# specbench

Multi-workload evaluation harness, accuracy invariance verifier, and adaptive speculative decoding config analyzer for **SpecForge + SGLang** (built for AIHT 2027 Track 2.2).

## Key Features

- **Three-Category Workload Suite (`specbench.workloads`)**: Standardized JSONL schema and starter suite covering `zh_chat` (中文对话), `code_agent` (代码与 Agent 轨迹), and `long_thinking` (长思考推理).
- **Speculative vs. Baseline Runner (`specbench.runner`)**: Targets SGLang `/generate` to capture `spec_accept_length`, `spec_verify_ct`, TPOT, and E2E latency (`ttft_ms=None` in non-streaming mode), plus an offline `--mock` mode (9-sample starter suite) for local CPU development & CI.
- **Accuracy Invariance Gate (`specbench.verify`)**: Verifies lossless evaluation accuracy (`exact` / `contains` / `numeric` graders) before and after enabling speculative decoding.
- **Draft Training ROI & Adaptive Recommender (`specbench.adaptive`)**: Quantifies payback days to answer *"when is it worth training a dedicated SpecForge draft?"* and emits per-category SGLang adaptive parameters (`speculative_num_steps`, `speculative_eagle_topk`, `speculative_num_draft_tokens`).

## Quickstart

```bash
pip install -e ".[dev]"

# 1. Export starter 3-class workloads
specbench export-workloads --out workloads.jsonl

# 2. Run offline mock benchmark + accuracy check + adaptive config & ROI report
specbench bench --workloads workloads.jsonl --mock

# 3. Run unit tests
pytest
```
