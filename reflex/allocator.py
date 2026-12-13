from __future__ import annotations

import torch

from .config import ReflexConfig


def _ranked_three_level_allocation(
    scores: torch.Tensor,
    *,
    low: int,
    middle: int,
    high: int,
    outer_fraction: float,
) -> torch.Tensor:
    """Assign symmetric low/middle/high groups while preserving exact block sum."""
    count = int(scores.numel())
    allocation = torch.full(
        (count,), middle, dtype=torch.long, device=scores.device
    )
    outer_count = int(count * outer_fraction)
    if count == 0 or outer_count == 0:
        return allocation

    clean_scores = torch.nan_to_num(
        scores.float(), nan=0.0, posinf=0.0, neginf=0.0
    )
    order = torch.argsort(clean_scores, stable=True)
    allocation[order[:outer_count]] = low
    allocation[order[-outer_count:]] = high
    return allocation


def frontier_progress_score(
    previous_confidence: torch.Tensor,
    earlier_confidence: torch.Tensor,
    config: ReflexConfig,
) -> torch.Tensor:
    """Compute the commitment-safe Frontier-Progress Score (FPS)."""
    has_velocity = torch.isfinite(earlier_confidence)
    velocity = torch.where(
        has_velocity,
        previous_confidence - earlier_confidence,
        torch.zeros_like(previous_confidence),
    )
    clip_bound = config.frontier_width / 2.0
    clipped_velocity = velocity.clamp(-clip_bound, clip_bound)
    predicted_confidence = (previous_confidence + clipped_velocity).clamp(0.0, 1.0)

    lower = config.commitment_threshold - config.frontier_width
    frontier_low = torch.sigmoid(
        (predicted_confidence - lower) / config.gate_temperature
    )
    upper_band = torch.sigmoid(
        (config.commitment_threshold - predicted_confidence)
        / config.gate_temperature
    )
    progress = torch.sigmoid(
        (config.velocity_reference - clipped_velocity)
        / config.gate_temperature
    )
    return frontier_low * (1.0 + config.stall_bonus_alpha * upper_band * progress)


def _smooth_role_budgets(
    delta: torch.Tensor,
    config: ReflexConfig,
) -> torch.Tensor:
    """Map signed block-relative offset delta = b(i) - a_t to integer expert counts."""
    past_decay = torch.exp(-(((-delta).clamp_min(1) - 1).float()) / config.tau_role)
    past_counts = torch.round(
        config.k_context_floor
        + (config.k_near_past - config.k_context_floor) * past_decay
    ).long()

    future_decay = torch.exp(-((delta.clamp_min(1) - 1).float()) / config.tau_role)
    future_counts = torch.round(
        config.k_future_floor
        + (config.k_future_top - config.k_future_floor) * future_decay
    ).long()

    counts = torch.full_like(delta, config.k_active, dtype=torch.long)
    counts = torch.where(delta < 0, past_counts, counts)
    counts = torch.where(delta > 0, future_counts, counts)
    return counts


def build_expert_counts(
    *,
    prompt_lengths: torch.Tensor,
    sequence_lengths: torch.Tensor,
    active_block: int,
    block_length: int,
    active_masked: torch.Tensor,
    previous_confidence: torch.Tensor,
    earlier_confidence: torch.Tensor,
    config: ReflexConfig,
) -> tuple[torch.Tensor, dict[str, int | float]]:
    """Apply smooth native-bounded RRB, then refine masked active-block tokens with FGER."""
    batch_size, sequence_width = active_masked.shape
    device = active_masked.device
    positions = torch.arange(sequence_width, device=device).unsqueeze(0)
    valid = positions < sequence_lengths.unsqueeze(1)
    prompt = positions < prompt_lengths.unsqueeze(1)

    # Target blocks are indexed from 1; all prompt positions share block index 0.
    relative_target_position = positions - prompt_lengths.unsqueeze(1)
    target_block = torch.div(
        relative_target_position.clamp_min(0),
        block_length,
        rounding_mode="floor",
    ) + 1
    block_ids = torch.where(prompt, torch.zeros_like(target_block), target_block)
    delta = block_ids - int(active_block)

    counts = _smooth_role_budgets(delta, config)
    counts = torch.where(valid, counts, torch.ones_like(counts))

    dynamic_tokens = 0
    high_tokens = 0
    low_tokens = 0
    for row in range(batch_size):
        indices = torch.where(active_masked[row])[0]
        if indices.numel() == 0:
            continue
        previous = previous_confidence[row, indices]
        if not torch.isfinite(previous).all():
            counts[row, indices] = config.k_current
            continue

        scores = frontier_progress_score(
            previous,
            earlier_confidence[row, indices],
            config,
        )
        assigned = _ranked_three_level_allocation(
            scores,
            low=config.k_current_low,
            middle=config.k_current,
            high=config.k_current_high,
            outer_fraction=config.outer_group_fraction,
        )
        counts[row, indices] = assigned
        dynamic_tokens += int(indices.numel())
        if config.current_offset > 0:
            high_tokens += int((assigned == config.k_current_high).sum().item())
            low_tokens += int((assigned == config.k_current_low).sum().item())

    active_values = counts[active_masked]
    stats: dict[str, int | float] = {
        "fger_dynamic_tokens": dynamic_tokens,
        "fger_high_tokens": high_tokens,
        "fger_low_tokens": low_tokens,
        "effective_top_k_min": int(counts[valid].min().item()),
        "effective_top_k_max": int(counts[valid].max().item()),
        "active_block_avg_k": (
            float(active_values.float().mean().item())
            if active_values.numel()
            else 0.0
        ),
    }
    return counts, stats
