# MoE Upcycling & Architecture Guide

PolyMerge includes a pure-tensor `MoEAssembler` that constructs Mixture-of-Experts (MoE) models from individual dense models without requiring complex deep learning training harnesses.

The routed-expert count always equals the number of expert model paths passed in; the numbers below are reference configurations, not fixed defaults.

---

## 1. Supported Target Architectures

### `mixtral` (Mistral / Mixtral-8x7B)
- **Structure:** one routed expert per provided model, Top-2 gating. Note the Mixtral block name is `block_sparse_moe`, not `mlp`.
- **Tensors Created:**
  - `model.layers.{i}.block_sparse_moe.gate.weight`: Shape `[num_experts, hidden_size]`.
  - `model.layers.{i}.block_sparse_moe.experts.{e}.{w1,w2,w3}.weight`.

### `qwen` (Qwen2-MoE / Qwen2.5-MoE)
- **Structure:** Top-8 routing (capped at the number of experts) and `shared_expert` copied from the base/shared checkpoint.
- **Not supported:** Qwen3.5/3.6 use fused `experts.gate_up_proj` / `experts.down_proj`; the assembler refuses these instead of writing an unloadable Qwen2-style layout.
- **Tensors Created:**
  - `model.layers.{i}.mlp.gate.weight`: Shape `[num_experts, hidden_size]`.
  - `model.layers.{i}.mlp.shared_expert.{gate_proj,up_proj,down_proj}.weight`.
  - `model.layers.{i}.mlp.experts.{e}.{gate_proj,up_proj,down_proj}.weight`.

### `deepseek` (DeepSeek-V2 / DeepSeek-V3)
- **Structure:** Fine-grained routed experts with Top-6 gating and unconditional shared experts.
- **Tensors Created:**
  - `model.layers.{i}.mlp.gate.weight`.
  - `model.layers.{i}.mlp.shared_expert.*`.
  - `model.layers.{i}.mlp.experts.{e}.*`.

### `gemma` (not implemented)
Gemma MoE requires a dedicated output config template; `target_format: gemma` now raises instead of writing MoE tensors under a dense Gemma architecture.

### `gigachat4` (GigaChat4-37B-A4B)
- **Structure:** Top-8 gating, one always-on shared expert (`n_shared_experts=1`), and a per-expert routing bias. Attention / linear-attention (`GigaChat4GatedDeltaNet`) and MLA indexer tensors are inherited unchanged from the base model; only the dense MLPs are upcycled.
- **Tensors Created:**
  - `model.layers.{i}.mlp.gate.weight`: Shape `[num_experts, hidden_size]`.
  - `model.layers.{i}.mlp.gate.e_score_correction_bias`: Shape `[num_experts]`.
  - `model.layers.{i}.mlp.shared_experts.{gate_proj,up_proj,down_proj}.weight` (note plural `shared_experts`).
  - `model.layers.{i}.mlp.experts.{e}.{gate_proj,up_proj,down_proj}.weight`.

---

## 2. Gate Initialization Modes

- **`uniform_random` (Recommended):**
  Initializes router weights from $\mathcal{U}(-\text{scale}, \text{scale})$ where $\text{scale} = \sqrt{1 / d_{\text{hidden}}}$. Guarantees unbiased exploration and maximum router entropy on start.
- **`random` (Normal):**
  Initializes router weights from $\mathcal{N}(0, 0.02^2)$.

---

## 3. Configuration & CLI Usage

### YAML Config (`moe_config.yaml`)
```yaml
models:
  - deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
  - Qwen/Qwen2.5-Coder-7B-Instruct
  - meta-llama/Llama-3.1-8B-Instruct
base_model: Qwen/Qwen2.5-7B
shared_expert: Qwen/Qwen2.5-7B
target_format: qwen
gate_mode: uniform_random
seed: 42
chunk_size_bytes: 2000000000
```

### CLI Command
```bash
polymerge moe_config.yaml -o ./assembled_moe --moe
```
