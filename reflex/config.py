from __future__ import annotations

import math
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ReflexConfig:
    """Default REFLEX configuration (native-bounded smooth RRB + commitment-safe FGER)."""

    block_length: int = 32
    commitment_threshold: float = 0.90

    # Stage 1: Refinement-Role Budgeting (RRB), strictly bounded within k_native.
    k_native: int = 8
    k_context_floor: int = 6
    tau_role: float = 2.0

    # Stage 2: Frontier-Guided Expert Reallocation (FGER, commitment-safe FPS).
    current_offset: int = 1
    outer_group_fraction: float = 0.25
    frontier_width: float = 0.25
    velocity_reference: float = 0.01
    gate_temperature: float = 0.05
    stall_bonus_alpha: float = 0.50

    @property
    def k_active(self) -> int:
        return self.k_native - 1

    @property
    def k_near_past(self) -> int:
        return self.k_native

    @property
    def k_future_top(self) -> int:
        return self.k_context_floor

    @property
    def k_future_floor(self) -> int:
        return self.k_context_floor - 1

    @property
    def k_current(self) -> int:
        return self.k_active

    @property
    def k_current_low(self) -> int:
        return self.k_current - self.current_offset

    @property
    def k_current_high(self) -> int:
        return self.k_current + self.current_offset

    def validate(
        self,
        num_experts: int | None = None,
        native_top_k: int | None = None,
    ) -> None:
        float_fields = (
            ("commitment_threshold", self.commitment_threshold),
            ("tau_role", self.tau_role),
            ("frontier_width", self.frontier_width),
            ("velocity_reference", self.velocity_reference),
            ("gate_temperature", self.gate_temperature),
            ("outer_group_fraction", self.outer_group_fraction),
            ("stall_bonus_alpha", self.stall_bonus_alpha),
        )
        for name, value in float_fields:
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite, got {value}.")
        if self.block_length <= 0:
            raise ValueError("block_length must be positive.")
        if not 0.0 < self.commitment_threshold <= 1.0:
            raise ValueError("commitment_threshold must be in (0, 1].")
        if self.k_native < 3:
            raise ValueError("k_native must be at least 3.")
        if self.k_future_floor < 1 or self.k_context_floor > self.k_native:
            raise ValueError("k_context_floor must satisfy 2 <= k_context_floor <= k_native.")
        if self.tau_role <= 0.0:
            raise ValueError("tau_role must be positive.")
        if self.current_offset < 0 or self.k_current_high > self.k_native:
            raise ValueError("Active-block reallocation must stay within k_native.")
        if self.k_current_low < 1:
            raise ValueError("k_current_low must be at least 1.")
        if not 0.0 < self.frontier_width <= self.commitment_threshold:
            raise ValueError("frontier_width must be in (0, commitment_threshold].")
        if self.gate_temperature <= 0.0:
            raise ValueError("gate_temperature must be positive.")
        if self.stall_bonus_alpha < 0.0:
            raise ValueError("stall_bonus_alpha must be non-negative.")
        if not 0.0 <= self.outer_group_fraction <= 0.5:
            raise ValueError("outer_group_fraction must be in [0, 0.5].")
        if num_experts is not None and self.k_native > num_experts:
            raise ValueError(
                f"k_native={self.k_native} exceeds num_experts={num_experts}."
            )
        if native_top_k is not None and self.k_native > native_top_k:
            raise ValueError(
                f"k_native={self.k_native} exceeds checkpoint native top_k={native_top_k}."
            )

    def to_dict(self) -> dict[str, int | float]:
        values = asdict(self)
        values.update(
            {
                "k_active": self.k_active,
                "k_near_past": self.k_near_past,
                "k_future_top": self.k_future_top,
                "k_future_floor": self.k_future_floor,
                "k_current": self.k_current,
                "k_current_low": self.k_current_low,
                "k_current_high": self.k_current_high,
            }
        )
        return values
