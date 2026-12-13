from __future__ import annotations

import json
import random
import time
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np
import torch
from lm_eval.__main__ import cli_evaluate
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from tqdm import tqdm
from transformers import AutoConfig, AutoModel, AutoTokenizer

from .config import ReflexConfig
from .generation import generate
from .routing import install_reflex_routing


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y", "on"}


def _resolve_dtype(name: str) -> torch.dtype:
    dtypes = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    try:
        return dtypes[str(name).lower()]
    except KeyError as exc:
        raise ValueError(f"Unsupported dtype: {name}") from exc


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _use_flash_attention(value: Any) -> bool:
    if str(value).strip().lower() == "auto":
        return find_spec("flash_attn") is not None
    return _as_bool(value)


@register_model("reflex_lladamoe")
class ReflexLLaDAMoE(LM):
    """Generation-only lm-evaluation-harness adapter for LLaDA-MoE."""

    def __init__(
        self,
        model_path: str = "inclusionAI/LLaDA-MoE-7B-A1B-Instruct",
        device: str = "cuda",
        dtype: str = "bfloat16",
        batch_size: int = 1,
        gen_length: int = 512,
        block_length: int = 32,
        threshold: float = 0.90,
        k_native: int = 8,
        k_context_floor: int = 6,
        tau_role: float = 2.0,
        current_offset: int = 1,
        frontier_width: float = 0.25,
        velocity_reference: float = 0.01,
        gate_temperature: float = 0.05,
        outer_group_fraction: float = 0.25,
        stall_bonus_alpha: float = 0.50,
        model_is_instruct: bool = True,
        use_flash_attention: str | bool = "auto",
        runtime_json: str | None = None,
        seed: int = 1234,
        **unexpected_kwargs: Any,
    ) -> None:
        if unexpected_kwargs:
            unknown = ", ".join(sorted(unexpected_kwargs))
            raise ValueError(f"Unsupported model_args for reflex_lladamoe: {unknown}")
        super().__init__()
        self.seed = int(seed)
        _set_seed(self.seed)
        self._rank = 0
        self._world_size = 1
        self.device = torch.device(device)
        self.batch_size = int(batch_size)
        self.gen_length = int(gen_length)
        self.is_instruct = _as_bool(model_is_instruct)
        self.runtime_json = Path(runtime_json) if runtime_json else None
        if self.batch_size < 1:
            raise ValueError("batch_size must be at least 1.")

        self.reflex_config = ReflexConfig(
            block_length=int(block_length),
            commitment_threshold=float(threshold),
            k_native=int(k_native),
            k_context_floor=int(k_context_floor),
            tau_role=float(tau_role),
            current_offset=int(current_offset),
            frontier_width=float(frontier_width),
            velocity_reference=float(velocity_reference),
            gate_temperature=float(gate_temperature),
            outer_group_fraction=float(outer_group_fraction),
            stall_bonus_alpha=float(stall_bonus_alpha),
        )

        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True)
        model_kwargs: dict[str, Any] = {}
        if _use_flash_attention(use_flash_attention):
            config.flash_attention = True
            model_kwargs["attn_implementation"] = "flash_attention_2"
        self.model = AutoModel.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=_resolve_dtype(dtype),
            config=config,
            **model_kwargs,
        ).to(self.device)
        self.model.eval()
        self.num_moe_layers = install_reflex_routing(self.model)
        native_top_k = getattr(config, "num_experts_per_tok", None)
        self.reflex_config.validate(
            num_experts=int(getattr(config, "num_experts", 64)),
            native_top_k=int(native_top_k) if native_top_k is not None else None,
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True
        )
        self.mask_id = int(
            self.tokenizer.mask_token_id
            if self.tokenizer.mask_token_id is not None
            else 126336
        )
        self._runtime = {
            "requests": 0,
            "wall_time_s": 0.0,
            "nfe_total": 0,
            "active_nfe_total": 0,
            "selected_expert_token_pairs": 0,
            "processed_token_layer_pairs": 0,
            "max_selected_experts_per_token": 0,
            "tokens_without_assignment_sum": 0,
            "tokens_over_top_k_sum": 0,
        }

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def world_size(self) -> int:
        return self._world_size

    def loglikelihood(self, requests: list[Any]) -> list[Any]:
        raise NotImplementedError("This adapter supports generation tasks.")

    def loglikelihood_rolling(self, requests: list[Any]) -> list[Any]:
        raise NotImplementedError("This adapter supports generation tasks.")

    def _render_prompt(self, question: str) -> torch.Tensor:
        if self.is_instruct:
            messages = [{"role": "user", "content": question}]
            question = self.tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=False,
            )
        ids = self.tokenizer(question)["input_ids"]
        return torch.tensor(ids, dtype=torch.long, device=self.device)

    def _update_runtime(
        self, runtime: dict[str, Any], batch_size: int, wall_time: float
    ) -> None:
        self._runtime["requests"] += batch_size
        self._runtime["wall_time_s"] += wall_time
        self._runtime["nfe_total"] += runtime["forward_passes"] * batch_size
        self._runtime["active_nfe_total"] += int(runtime["active_forward_passes"])
        for key in (
            "selected_expert_token_pairs",
            "processed_token_layer_pairs",
            "tokens_without_assignment_sum",
            "tokens_over_top_k_sum",
        ):
            self._runtime[key] += int(runtime[key])
        self._runtime["max_selected_experts_per_token"] = max(
            self._runtime["max_selected_experts_per_token"],
            runtime["max_selected_experts_per_token"],
        )

    def _runtime_summary(self) -> dict[str, Any]:
        requests = max(1, int(self._runtime["requests"]))
        processed = int(self._runtime["processed_token_layer_pairs"])
        return {
            **self._runtime,
            "nfe_per_sample": self._runtime["nfe_total"] / requests,
            "active_nfe_per_sample": self._runtime["active_nfe_total"] / requests,
            "selected_expert_token_pairs_per_sample": (
                self._runtime["selected_expert_token_pairs"] / requests
            ),
            "avg_k": (
                self._runtime["selected_expert_token_pairs"] / processed
                if processed
                else 0.0
            ),
            "batch_size": self.batch_size,
            "gen_length": self.gen_length,
            "seed": self.seed,
            "route_mode": "token_choice",
            "num_moe_layers": self.num_moe_layers,
            "reflex_config": self.reflex_config.to_dict(),
        }

    def generate_until(self, requests: list[Any]) -> list[str]:
        outputs: list[str] = []
        batches = [
            requests[start : start + self.batch_size]
            for start in range(0, len(requests), self.batch_size)
        ]
        for batch in tqdm(batches, desc="Generating"):
            prompts: list[torch.Tensor] = []
            stop_sequences: list[list[str]] = []
            humaneval_flags: list[bool] = []
            for request in batch:
                prompts.append(self._render_prompt(request.args[0]))
                until = request.args[1].get("until", [])
                stop_sequences.append([until] if isinstance(until, str) else list(until))
                document = getattr(request, "doc", {}) or {}
                humaneval_flags.append(
                    str(document.get("task_id", "")).lower().startswith("humaneval")
                )

            start = time.perf_counter()
            generated, runtime = generate(
                self.model,
                prompts,
                gen_length=self.gen_length,
                mask_id=self.mask_id,
                config=self.reflex_config,
            )
            self._update_runtime(runtime, len(batch), time.perf_counter() - start)

            eos_id = getattr(self.tokenizer, "eos_token_id", None)
            for index, prompt in enumerate(prompts):
                completion = generated[
                    index, prompt.numel() : prompt.numel() + self.gen_length
                ]
                if eos_id is not None:
                    eos_positions = torch.where(completion == int(eos_id))[0]
                    if eos_positions.numel() > 0:
                        completion = completion[: int(eos_positions[0].item())]
                text = self.tokenizer.decode(
                    completion,
                    skip_special_tokens=humaneval_flags[index],
                )
                if not humaneval_flags[index]:
                    for stop in stop_sequences[index]:
                        if stop and stop in text:
                            text = text.split(stop, 1)[0]
                    text = self.tokenizer.decode(
                        self.tokenizer(text)["input_ids"],
                        skip_special_tokens=True,
                    )
                outputs.append(text)

            if self.runtime_json:
                self.runtime_json.parent.mkdir(parents=True, exist_ok=True)
                self.runtime_json.write_text(
                    json.dumps(self._runtime_summary(), indent=2),
                    encoding="utf-8",
                )
        return outputs


if __name__ == "__main__":
    cli_evaluate()
