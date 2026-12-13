from __future__ import annotations

import types
from typing import Any

import torch
import torch.nn.functional as F


def _is_llada_moe_block(module: Any) -> bool:
    return (
        module.__class__.__name__ == "LLaDAMoESparseMoeBlock"
        and hasattr(module, "gate")
        and hasattr(module, "experts")
        and hasattr(module, "num_experts")
    )


def _reflex_forward(self: Any, hidden_states: torch.Tensor) -> torch.Tensor:
    batch_size, sequence_length, hidden_dim = hidden_states.shape
    flat_hidden = hidden_states.reshape(-1, hidden_dim)
    token_count = flat_hidden.shape[0]

    context = getattr(self, "_reflex_context", None)
    if context is None:
        counts = torch.full(
            (token_count,),
            int(self.top_k),
            dtype=torch.long,
            device=flat_hidden.device,
        )
        valid = torch.ones(token_count, dtype=torch.bool, device=flat_hidden.device)
    else:
        counts = context["expert_counts"].to(
            device=flat_hidden.device, dtype=torch.long
        ).reshape(-1)
        valid = context["valid_mask"].to(
            device=flat_hidden.device, dtype=torch.bool
        ).reshape(-1)
        if counts.numel() != token_count or valid.numel() != token_count:
            raise RuntimeError(
                "Routing context shape does not match the current hidden states."
            )

    counts = counts.clamp(1, int(self.num_experts))
    router_logits = self.gate(flat_hidden)
    full_weights = F.softmax(router_logits, dim=1, dtype=torch.float32)
    if getattr(self, "expert_bias", None) is not None:
        full_weights = full_weights + self.expert_bias

    max_k = int(counts.max().item())
    routing_weights, selected_experts = torch.topk(full_weights, max_k, dim=-1)
    rank_mask = (
        torch.arange(max_k, device=counts.device).unsqueeze(0)
        < counts.unsqueeze(1)
    ) & valid.unsqueeze(1)
    routing_weights = torch.where(
        rank_mask, routing_weights, torch.zeros_like(routing_weights)
    )
    if bool(getattr(self, "norm_topk_prob", False)):
        routing_weights = routing_weights / routing_weights.sum(
            dim=-1, keepdim=True
        ).clamp_min(torch.finfo(routing_weights.dtype).eps)
    routing_weights = routing_weights.to(flat_hidden.dtype)

    output = torch.zeros_like(flat_hidden)
    expert_mask = F.one_hot(
        selected_experts, num_classes=int(self.num_experts)
    ).permute(2, 1, 0)
    expert_mask = expert_mask & rank_mask.transpose(0, 1).unsqueeze(0)

    for expert_index, expert in enumerate(self.experts):
        rank_indices, token_indices = torch.where(expert_mask[expert_index])
        if token_indices.numel() == 0:
            continue
        current = flat_hidden[token_indices]
        weighted = expert(current) * routing_weights[
            token_indices, rank_indices, None
        ]
        output.index_add_(0, token_indices, weighted.to(flat_hidden.dtype))

    dispatched_counts = expert_mask.sum(dim=(0, 1))
    valid_dispatched = dispatched_counts[valid]
    valid_requested = counts[valid]
    self.last_reflex_stats = {
        "selected_pairs": int(valid_dispatched.sum().item()),
        "processed_tokens": int(valid_dispatched.numel()),
        "effective_top_k_min": int(valid_dispatched.min().item()),
        "effective_top_k_max": int(valid_dispatched.max().item()),
        "max_selected_experts_per_token": int(valid_dispatched.max().item()),
        "tokens_without_assignment_sum": int((valid_dispatched == 0).sum().item()),
        "tokens_over_top_k_sum": int((valid_dispatched > valid_requested).sum().item()),
    }
    return output.reshape(batch_size, sequence_length, hidden_dim)


def install_reflex_routing(model: Any) -> int:
    """Install variable token-choice routing on all LLaDA-MoE sparse blocks."""
    patched = 0
    for module in model.modules():
        if not _is_llada_moe_block(module):
            continue
        if not hasattr(module, "_reflex_original_forward"):
            module._reflex_original_forward = module.forward
        module._reflex_context = None
        module.last_reflex_stats = {}
        module.forward = types.MethodType(_reflex_forward, module)
        patched += 1
    if patched == 0:
        raise RuntimeError(
            "No LLaDAMoESparseMoeBlock was found. "
            "Use the official LLaDA-MoE checkpoint with trust_remote_code=True."
        )
    return patched


def set_routing_context(
    model: Any,
    expert_counts: torch.Tensor,
    valid_mask: torch.Tensor,
) -> None:
    context = {
        "expert_counts": expert_counts.detach(),
        "valid_mask": valid_mask.detach(),
    }
    for module in model.modules():
        if hasattr(module, "_reflex_context"):
            module._reflex_context = context


def clear_routing_context(model: Any) -> None:
    for module in model.modules():
        if hasattr(module, "_reflex_context"):
            module._reflex_context = None


def collect_forward_routing_stats(model: Any) -> dict[str, int]:
    layers = [
        module.last_reflex_stats
        for module in model.modules()
        if isinstance(getattr(module, "last_reflex_stats", None), dict)
        and module.last_reflex_stats
    ]
    if not layers:
        raise RuntimeError("No REFLEX routing statistics were produced.")
    return {
        "num_moe_layers": len(layers),
        "selected_pairs": sum(int(item["selected_pairs"]) for item in layers),
        "processed_token_layer_pairs": sum(
            int(item["processed_tokens"]) for item in layers
        ),
        "effective_top_k_min": min(
            int(item["effective_top_k_min"]) for item in layers
        ),
        "effective_top_k_max": max(
            int(item["effective_top_k_max"]) for item in layers
        ),
        "max_selected_experts_per_token": max(
            int(item["max_selected_experts_per_token"]) for item in layers
        ),
        "tokens_without_assignment_sum": sum(
            int(item["tokens_without_assignment_sum"]) for item in layers
        ),
        "tokens_over_top_k_sum": sum(
            int(item["tokens_over_top_k_sum"]) for item in layers
        ),
    }
