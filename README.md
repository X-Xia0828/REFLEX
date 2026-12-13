<div align="center">

### REFLEX: Rethinking MoE Inference as Refinement-Aware Compute Allocation in Diffusion Language Models

<p align="center">
  <a href="https://aaai.org/"><img src="https://img.shields.io/badge/AAAI-2027-2f6fbb" alt="AAAI 2027" height="20"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776ab" alt="Python 3.10+" height="20"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c" alt="PyTorch 2.4+" height="20"></a>
</p>

Official implementation of **REFLEX** (**RE**finement-aware **FLEX**ible expert allocation), accepted by **AAAI 2027**.

</div>

---

## 🖼️ Framework

<div align="center">
  <img src="assets/framework.png" alt="REFLEX framework" width="95%">
</div>

REFLEX preserves each token's pretrained router ranking and organizes expert-count allocation through two training-free stages bounded above by the native top-$K_0$ ceiling ($K \le K_0$):

- **Refinement-Role Budgeting (RRB):** maps signed block-relative offsets to a smooth exponential structural prior over prompt, past, active, and future positions.
- **Frontier-Guided Expert Reallocation (FGER):** scores unresolved active-block tokens with a commitment-safe Frontier-Progress Score (FPS) and applies exact zero-sum reallocation within $\{K_0-2, K_0-1, K_0\}$.

## 🗂️ Repository Structure

```text
REFLEX/
|-- requirements.txt                 # Python dependencies
|-- assets/
|   `-- framework.png                # README framework figure
|-- paper/
|   |-- main.pdf                     # Main paper
|   `-- appendix.pdf                 # Appendix
|-- reflex/
|   |-- __init__.py
|   |-- allocator.py                 # Smooth native-bounded RRB and commitment-safe FGER
|   |-- config.py                    # Default REFLEX configuration
|   |-- generation.py                # Block-wise confidence-threshold decoding
|   |-- routing.py                   # LLaDA-MoE token-choice routing integration
|   |-- lm_eval_adapter.py           # lm-evaluation-harness adapter
|   |-- postprocess_humaneval.py     # HumanEval completion sanitization and pass@1
|   |-- postprocess_mbpp.py          # MBPP completion sanitization and pass@1
|   `-- sanitize.py                  # Entry-point dependency closure extractor
`-- scripts/
    |-- run_gsm8k.sh                 # GSM8K (5-shot, gen_length=512)
    |-- run_math500.sh               # Math500 (4-shot, gen_length=512)
    |-- run_mbpp.sh                  # MBPP (3-shot, gen_length=512)
    `-- run_humaneval.sh             # HumanEval (0-shot, gen_length=512)
```

## ⚙️ Installation

Create a clean environment:

```bash
conda create -n reflex python=3.10
conda activate reflex
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## 🚀 Quick Start

Run benchmark evaluations (loads `inclusionAI/LLaDA-MoE-7B-A1B-Instruct` by default, or set `MODEL_PATH` to a local checkpoint directory):

```bash
GPU_ID=0 MODEL_PATH=/path/to/model bash scripts/run_gsm8k.sh
GPU_ID=0 MODEL_PATH=/path/to/model bash scripts/run_math500.sh
GPU_ID=0 MODEL_PATH=/path/to/model bash scripts/run_mbpp.sh
GPU_ID=0 MODEL_PATH=/path/to/model bash scripts/run_humaneval.sh
```

Each script writes `lm-eval` results and `runtime.json` (recording batch NFE, active NFE, AvgK, selected expert-token pairs, and routing diagnostics) under `outputs/<task>/<run_id>/`. HumanEval and MBPP execute model-generated Python code and should be run in a sandboxed environment.

## 🔧 Key Arguments

Arguments are defined in `reflex/config.py` and can be overridden via `--model_args` in `reflex/lm_eval_adapter.py`:

| Argument | Default | Description |
| --- | ---: | --- |
| `gen_length` | `512` | Target generation length ($n$) |
| `block_length` | `32` | Block size for semi-autoregressive decoding ($n_{\mathrm{blk}}$) |
| `threshold` | `0.90` | Confidence commitment threshold ($\theta$) |
| `k_native` | `8` | Native router top-$k$ ceiling ($K_0$) |
| `k_context_floor` | `6` | Far-past context expert floor ($K_{\mathrm{ctx}}$) |
| `tau_role` | `2.0` | Stage-1 spatial decay scale ($\tau_{\mathrm{role}}$) |
| `current_offset` | `1` | Stage-2 symmetric active-block swap offset ($\delta$) |
| `outer_group_fraction` | `0.25` | Top/bottom active-block reallocation fraction ($q$) |
| `frontier_width` | `0.25` | Commitment-frontier width ($w_{\mathrm{cf}}$) |
| `velocity_reference` | `0.01` | Slow-progress velocity reference ($v_{\mathrm{ref}}$) |
| `gate_temperature` | `0.05` | Sigmoid gate temperature ($\tau$) |
| `stall_bonus_alpha` | `0.50` | Stall-priority bonus weight ($\alpha$) |

## 📚 Citation

If this repository is useful for your research, please cite our paper:

```bibtex
@inproceedings{xia2027reflex,
  title     = {REFLEX: Rethinking MoE Inference as Refinement-Aware Compute Allocation in Diffusion Language Models},
  author    = {Xiang Xia and Cheng Yan and Yiming Zhang and Jiazheng Liu and Hongyu Zhang and Wuyang Zhang},
  booktitle = {Proceedings of the 41st AAAI Conference on Artificial Intelligence (AAAI)},
  address   = {Montreal, Canada},
  year      = {2027}
}
```
