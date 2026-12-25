"""Three-category speculative decoding workload suite (zh_chat / code_agent / long_thinking)."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, List, Optional

WORKLOAD_CATEGORIES = ("zh_chat", "code_agent", "long_thinking")


@dataclass(slots=True)
class WorkloadSample:
    """Single prompt sample belonging to one of the three Track 2.2 workload classes."""

    sample_id: str
    category: str  # zh_chat | code_agent | long_thinking
    prompt: str
    expected_answer: Optional[str] = None
    max_new_tokens: int = 256
    grader: str = "exact"  # exact | contains | numeric

    def to_dict(self) -> dict:
        data = asdict(self)
        return {k: v for k, v in data.items() if v is not None}

    @classmethod
    def from_dict(cls, data: dict) -> "WorkloadSample":
        cat = str(data["category"])
        if cat not in WORKLOAD_CATEGORIES:
            raise ValueError(f"Invalid category '{cat}'. Must be one of {WORKLOAD_CATEGORIES}")
        return cls(
            sample_id=str(data["sample_id"]),
            category=cat,
            prompt=str(data["prompt"]),
            expected_answer=(
                str(data["expected_answer"]) if data.get("expected_answer") is not None else None
            ),
            max_new_tokens=int(data.get("max_new_tokens", 256)),
            grader=str(data.get("grader", "exact")),
        )


def build_starter_workloads() -> List[WorkloadSample]:
    """Return a clean starter benchmark spanning all three required workload categories."""
    return [
        # 1. Chinese dialogue (zh_chat)
        WorkloadSample(
            sample_id="zh-001",
            category="zh_chat",
            prompt="请用一句话解释为什么 KV Cache 能显著加速大模型自回归解码，并给出关键词“重复计算”。",
            expected_answer="重复计算",
            max_new_tokens=128,
            grader="contains",
        ),
        WorkloadSample(
            sample_id="zh-002",
            category="zh_chat",
            prompt="把下面这句话改写成更简洁的书面语：我觉得这个方案其实还可以再稍微优化一下细节。只输出改写结果。",
            expected_answer="优化",
            max_new_tokens=64,
            grader="contains",
        ),
        WorkloadSample(
            sample_id="zh-003",
            category="zh_chat",
            prompt="中国四大名著中，作者是吴承恩的是哪一部？只回答书名。",
            expected_answer="西游记",
            max_new_tokens=32,
            grader="contains",
        ),
        # 2. Code & Agent trajectories (code_agent)
        WorkloadSample(
            sample_id="code-001",
            category="code_agent",
            prompt=(
                "You are a coding agent. Write a Python function `lru_evict(order: list[str]) -> str` "
                "that pops and returns the oldest key (index 0). Include `def lru_evict`."
            ),
            expected_answer="def lru_evict",
            max_new_tokens=192,
            grader="contains",
        ),
        WorkloadSample(
            sample_id="code-002",
            category="code_agent",
            prompt=(
                "Tool schema: search_logs(service: str, level: str). "
                "User: Find ERROR logs for kv-router. Output a JSON tool call with service='kv-router'."
            ),
            expected_answer="kv-router",
            max_new_tokens=128,
            grader="contains",
        ),
        WorkloadSample(
            sample_id="code-003",
            category="code_agent",
            prompt=(
                "Fix the off-by-one bug in `range(1, n)` when summing 1..n inclusive. "
                "State the fixed expression `range(1, n + 1)`."
            ),
            expected_answer="range(1, n + 1)",
            max_new_tokens=128,
            grader="contains",
        ),
        # 3. Long-thinking / CoT reasoning (long_thinking)
        WorkloadSample(
            sample_id="think-001",
            category="long_thinking",
            prompt=(
                "A KV cache holds 256 pages of 16 tokens each. A prompt has 640 tokens and hits 75% "
                "of its pages. Reason step by step and end with the number of cached tokens."
            ),
            expected_answer="480",
            max_new_tokens=512,
            grader="numeric",
        ),
        WorkloadSample(
            sample_id="think-002",
            category="long_thinking",
            prompt=(
                "If speculative decoding drafts 4 tokens per step and accepts on average 2.5 tokens "
                "plus 1 bonus token, how many total tokens are produced in 10 verify steps? End with the integer."
            ),
            expected_answer="35",
            max_new_tokens=512,
            grader="numeric",
        ),
        WorkloadSample(
            sample_id="think-003",
            category="long_thinking",
            prompt=(
                "Solve for x: 3x + 7 = 40. Show brief reasoning and finish with the integer value of x."
            ),
            expected_answer="11",
            max_new_tokens=256,
            grader="numeric",
        ),
    ]


def save_workloads_jsonl(samples: Iterable[WorkloadSample], path: str | Path) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for s in samples:
            fh.write(json.dumps(s.to_dict(), ensure_ascii=False) + "\n")


def load_workloads_jsonl(path: str | Path) -> List[WorkloadSample]:
    samples: List[WorkloadSample] = []
    with Path(path).open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            samples.append(WorkloadSample.from_dict(json.loads(line)))
    return samples
