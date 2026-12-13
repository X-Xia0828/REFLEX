# Copyright 2025 NVIDIA CORPORATION & AFFILIATES (adapted from Fast-dLLM / LLaDA)
# Modifications Copyright 2026 REFLEX Authors.
# Licensed under the Apache License, Version 2.0 (see LICENSE and NOTICE.md).

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F

from .allocator import build_expert_counts
from .config import ReflexConfig
from .routing import (
    clear_routing_context,
    collect_forward_routing_stats,
    set_routing_context,
)


def _as_prompt_list(
    prompt: torch.Tensor | Sequence[torch.Tensor], device: torch.device
) -> list[torch.Tensor]:
    if isinstance(prompt, torch.Tensor):
        if prompt.ndim == 1:
            rows = [prompt]
        elif prompt.ndim == 2:
            rows = [row for row in prompt]
        else:
            raise ValueError("prompt must be a 1D/2D tensor or a sequence.")
    else:
        rows = list(prompt)
    if not rows:
        raise ValueError("At least one prompt is required.")
    return [row.to(device=device, dtype=torch.long).reshape(-1) for row in rows]


def _model_forward(
    model: Any, tokens: torch.Tensor, valid_mask: torch.Tensor
) -> torch.Tensor:
    if not bool(valid_mask.all()):
        raise RuntimeError(
            "Variable-length batching is disabled because the upstream "
            "LLaDA-MoE checkpoint ignores attention_mask. Use batch_size=1 "
            "or equal-length prompts."
        )
    return model(tokens).logits


def _commit_tokens(
    logits: torch.Tensor,
    tokens: torch.Tensor,
    active_masked: torch.Tensor,
    threshold: float,
    mask_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Compute token confidence over the full vocabulary distribution.
    probabilities = F.softmax(logits.to(torch.float64), dim=-1)
    predictions = torch.argmax(logits, dim=-1)
    confidence = torch.gather(
        probabilities, dim=-1, index=predictions.unsqueeze(-1)
    ).squeeze(-1)

    # Fall back to the highest-scoring non-mask token if argmax selects mask_id.
    if 0 <= mask_id < logits.shape[-1] and bool((predictions == mask_id).any()):
        non_mask_logits = logits.clone()
        non_mask_logits[..., mask_id] = -torch.inf
        non_mask_predictions = torch.argmax(non_mask_logits, dim=-1)
        predictions = torch.where(
            predictions == mask_id, non_mask_predictions, predictions
        )

    eligible_confidence = torch.where(
        active_masked,
        confidence,
        torch.full_like(confidence, -torch.inf),
    )
    commit = active_masked & (confidence >= threshold)
    best = torch.argmax(eligible_confidence, dim=1, keepdim=True)
    forced = torch.zeros_like(commit).scatter_(1, best, True)
    commit = commit | (forced & active_masked)
    updated = torch.where(commit, predictions, tokens)
    return updated, confidence.to(torch.float32), commit


@torch.no_grad()
def generate(
    model: Any,
    prompt: torch.Tensor | Sequence[torch.Tensor],
    *,
    gen_length: int = 512,
    mask_id: int = 126336,
    config: ReflexConfig | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Generate with threshold decoding and REFLEX expert allocation."""
    config = config or ReflexConfig()
    config.validate()
    if gen_length <= 0 or gen_length % config.block_length != 0:
        raise ValueError("gen_length must be a positive multiple of block_length.")

    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prompts = _as_prompt_list(prompt, device)
    prompt_lengths = torch.tensor(
        [row.numel() for row in prompts], device=device, dtype=torch.long
    )
    sequence_lengths = prompt_lengths + gen_length
    batch_size = len(prompts)
    sequence_width = int(sequence_lengths.max().item())

    tokens = torch.full(
        (batch_size, sequence_width),
        mask_id,
        dtype=torch.long,
        device=device,
    )
    for row_index, row in enumerate(prompts):
        tokens[row_index, : row.numel()] = row

    positions = torch.arange(sequence_width, device=device).unsqueeze(0)
    valid_mask = positions < sequence_lengths.unsqueeze(1)
    previous_confidence = torch.full(
        tokens.shape, torch.nan, dtype=torch.float32, device=device
    )
    earlier_confidence = torch.full_like(previous_confidence, torch.nan)

    totals = {
        "forward_passes": 0,
        "active_forward_passes": 0,
        "selected_expert_token_pairs": 0,
        "processed_token_layer_pairs": 0,
        "effective_top_k_min": config.k_current_high,
        "effective_top_k_max": 0,
        "max_selected_experts_per_token": 0,
        "tokens_without_assignment_sum": 0,
        "tokens_over_top_k_sum": 0,
        "fger_dynamic_tokens": 0,
        "fger_high_tokens": 0,
        "fger_low_tokens": 0,
    }

    num_blocks = gen_length // config.block_length
    try:
        for block_index_zero in range(num_blocks):
            active_block = block_index_zero + 1
            block_start = prompt_lengths + block_index_zero * config.block_length
            block_end = torch.minimum(
                block_start + config.block_length, sequence_lengths
            )
            active_block_mask = (
                (positions >= block_start.unsqueeze(1))
                & (positions < block_end.unsqueeze(1))
                & valid_mask
            )

            previous_confidence.fill_(torch.nan)
            earlier_confidence.fill_(torch.nan)
            while True:
                active_masked = (
                    (tokens == mask_id) & active_block_mask & valid_mask
                )
                if not bool(active_masked.any()):
                    break

                expert_counts, allocation_stats = build_expert_counts(
                    prompt_lengths=prompt_lengths,
                    sequence_lengths=sequence_lengths,
                    active_block=active_block,
                    block_length=config.block_length,
                    active_masked=active_masked,
                    previous_confidence=previous_confidence,
                    earlier_confidence=earlier_confidence,
                    config=config,
                )
                set_routing_context(model, expert_counts, valid_mask)
                logits = _model_forward(model, tokens, valid_mask)
                routing_stats = collect_forward_routing_stats(model)
                tokens, confidence, _ = _commit_tokens(
                    logits,
                    tokens,
                    active_masked,
                    config.commitment_threshold,
                    mask_id,
                )

                earlier_confidence = torch.where(
                    active_block_mask,
                    previous_confidence,
                    earlier_confidence,
                )
                previous_confidence = torch.where(
                    active_block_mask,
                    confidence,
                    previous_confidence,
                )

                totals["forward_passes"] += 1
                totals["active_forward_passes"] += int(
                    active_masked.any(dim=1).sum().item()
                )
                totals["selected_expert_token_pairs"] += routing_stats[
                    "selected_pairs"
                ]
                totals["processed_token_layer_pairs"] += routing_stats[
                    "processed_token_layer_pairs"
                ]
                totals["max_selected_experts_per_token"] = max(
                    totals["max_selected_experts_per_token"],
                    routing_stats["max_selected_experts_per_token"],
                )
                totals["effective_top_k_min"] = min(
                    totals["effective_top_k_min"],
                    routing_stats["effective_top_k_min"],
                )
                totals["effective_top_k_max"] = max(
                    totals["effective_top_k_max"],
                    routing_stats["effective_top_k_max"],
                )
                totals["tokens_without_assignment_sum"] += routing_stats[
                    "tokens_without_assignment_sum"
                ]
                totals["tokens_over_top_k_sum"] += routing_stats[
                    "tokens_over_top_k_sum"
                ]
                for key in (
                    "fger_dynamic_tokens",
                    "fger_high_tokens",
                    "fger_low_tokens",
                ):
                    totals[key] += int(allocation_stats[key])
    finally:
        clear_routing_context(model)

    processed = totals["processed_token_layer_pairs"]
    runtime: dict[str, Any] = {
        **totals,
        "avg_k": (
            totals["selected_expert_token_pairs"] / processed
            if processed
            else 0.0
        ),
        "batch_size": batch_size,
        "prompt_tokens": int(prompt_lengths.sum().item()),
        "generated_tokens": int(batch_size * gen_length),
        "gen_length": gen_length,
        "num_blocks": num_blocks,
        "route_mode": "token_choice",
        "reflex_config": config.to_dict(),
    }
    return tokens, runtime
