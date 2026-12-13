# Copyright 2025 NVIDIA CORPORATION & AFFILIATES (adapted from Fast-dLLM / Dream)
# Modifications Copyright 2026 REFLEX Authors.
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE.md).

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import evaluate

from .sanitize import sanitize


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _extract_completion(sample: dict[str, Any]) -> str:
    response = sample["resps"][0][0]
    response = response.split("```python\n", 1)[-1].split("```", 1)[0]
    return sanitize(
        sample["doc"]["prompt"] + "\n" + response,
        sample["doc"]["entry_point"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sanitize HumanEval generations and compute pass@1."
    )
    parser.add_argument("samples", type=Path, help="lm-eval HumanEval samples JSONL")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Cleaned output JSONL (default: <samples>.cleaned.jsonl)",
    )
    args = parser.parse_args()

    os.environ["HF_ALLOW_CODE_EVAL"] = "1"
    samples = _read_jsonl(args.samples)
    metric = evaluate.load("code_eval")
    output_path = args.output or args.samples.with_suffix(
        args.samples.suffix + ".cleaned.jsonl"
    )

    results = []
    passed = []
    for sample in samples:
        completion = _extract_completion(sample)
        score = metric.compute(
            references=[sample["target"]],
            predictions=[[completion]],
            k=[1],
        )[0]["pass@1"]
        passed.append(float(score))
        results.append(
            {
                "task_id": sample["doc"]["task_id"],
                "completion": completion,
                "pass_at_1": float(score),
            }
        )

    with output_path.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
    print(json.dumps({"pass@1": sum(passed) / len(passed), "output": str(output_path)}))


if __name__ == "__main__":
    main()
