# Copyright 2025 NVIDIA CORPORATION & AFFILIATES (adapted from Fast-dLLM / Dream)
# Modifications Copyright 2026 REFLEX Authors.
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE.md).

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

import evaluate

from .sanitize import sanitize


def _extract_function_name(code: str) -> str | None:
    match = re.search(r"def\s+(\w+)\s*\(", code)
    return match.group(1) if match else None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def evaluate_mbpp_samples(samples_path: Path) -> tuple[float, Path]:
    os.environ["HF_ALLOW_CODE_EVAL"] = "1"
    code_eval = evaluate.load("code_eval")
    samples = _read_jsonl(samples_path)

    references = [sample["target"] for sample in samples]
    predictions = [
        [
            sanitize(
                sample["doc"]["text"]
                + "\n"
                + sample["resps"][0][0].split("```python\n", 1)[-1].split("```")[0],
                _extract_function_name(sample["doc"].get("code", "")),
            )
        ]
        for sample in samples
    ]

    scores = [
        float(code_eval.compute(references=[ref], predictions=[pred], k=[1])[0]["pass@1"])
        for ref, pred in zip(references, predictions)
    ]
    mean_score = sum(scores) / len(scores) if scores else 0.0

    cleaned_path = samples_path.with_name(samples_path.name + ".cleaned.jsonl")
    records = [
        {
            "task_id": sample["doc"]["task_id"],
            "completion": pred,
            "pass_at_1": score,
        }
        for sample, pred, score in zip(samples, predictions, scores)
    ]
    with cleaned_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    return mean_score, cleaned_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Sanitize and score MBPP samples.")
    parser.add_argument("samples_jsonl", type=Path)
    args = parser.parse_args()
    score, cleaned_path = evaluate_mbpp_samples(args.samples_jsonl)
    print(f"Cleaned MBPP pass@1: {score:.4f}")
    print(f"Saved cleaned predictions to {cleaned_path}")


if __name__ == "__main__":
    main()
