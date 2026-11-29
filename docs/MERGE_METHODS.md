# Core Merging & Merge Methods

PolyMerge performs architecture-agnostic merging directly on PyTorch `safetensors` and quantized `gguf` files. It streams weights tensor-by-tensor, avoiding the memory overhead of loading full Hugging Face model classes.

Stochastic methods (DARE/TIES, DELLA, OmniMerge, SCE) are seeded: one YAML
config plus `seed` (default `42`, override with `--seed`) reproduces the same
weights. `weight` must be finite and `density` must be in `(0, 1]`; both are
validated when the config is loaded. Every method also rejects mismatched
`weights`/`densities` list lengths. DELLA `epsilon` must be in `[0, 1]` and
OmniMerge `darex_q` in `(0, 1]`.

---

## 1. Supported Merge Methods

### `linear` (Weighted Linear Interpolation)
Computes a weighted average of model weights:
$$W_{\text{merged}} = \sum_{i=1}^K w_i W_i$$
- **When to use:** Blending models with identical baselines or checkpoints from the same fine-tuning run.
- **Parameters:**
  - `normalize` (bool, default `true`): Normalizes weights such that $\sum w_i = 1.0$.

### `slerp` (Spherical Linear Interpolation)
Interpolates two models along the spherical hypersphere:
$$W_{\text{merged}} = \frac{\sin((1-t)\theta)}{\sin\theta} W_1 + \frac{\sin(t\theta)}{\sin\theta} W_2$$
- **When to use:** Merging exactly 2 models to preserve directional geometric features.
- **Parameters:**
  - `weight` (float, default `0.5`): Interpolation factor $t \in [0.0, 1.0]$.
- **Limit:** passing more than 2 models raises an error instead of silently ignoring extras; use `nuslerp` or `karcher` for 3+ models.

### `task_arithmetic`
Adds task vectors ($\tau_i = W_i - W_{\text{base}}$) to the base model:
$$W_{\text{merged}} = W_{\text{base}} + \lambda \sum_{i=1}^K w_i (W_i - W_{\text{base}})$$
- **When to use:** Combining distinct capabilities (e.g. Code + Math + Chat) into a single base model.
- **Parameters:**
  - `scaling_factor` (float, default `1.0`): Global multiplier $\lambda$.

### `ties` / `dare_ties`
Trim, Elect Sign, and Merge with DARE Bernoulli drop:
1. **DARE Drop:** Drop random parameter deltas with keep probability $d$, rescale by $1/d$.
2. **TIES Sign Consensus:** Compute consensus sign $\text{sign}(\sum \delta_i)$ and zero out conflicting signs.
3. **Disjoint Merge:** Average only surviving, non-conflicting deltas.
- **Parameters:**
  - `density` (float, default `1.0`): Keep probability $d \in (0.0, 1.0]$; set below 1.0 for actual DARE dropout.
  - `weight` (float, default `1.0`): Source weight.

### `della` (MAGPRUNE Drop)
Replaces uniform Bernoulli drop with magnitude-proportional rank drop (MAGPRUNE):
- Parameters with larger absolute deltas have higher survival probability:
  $$p = \min\left(1.0, \frac{|\delta|}{\text{threshold}} \cdot d\right) \cdot (1 - \epsilon) + \epsilon$$
- **Parameters:**
  - `density` (float, default `1.0`): Keep density; DARE-style dropout is skipped at 1.0.
  - `epsilon` (float, default `0.15`): Minimum probability floor.

### `omnimerge_v2`
The state-of-the-art method from `omnimergekit`:
1. **OBIM-lite:** Deterministic top-$k$ masking by $|\delta|$ (preserves most impactful weights).
2. **DAREx:** Rescaling by $1/q$ rather than $1/d$, preventing variance explosion.
3. **EMR Election:** Elects consensus sign from weighted sum, amplitude from maximum absolute delta.
- **Parameters:**
  - `darex_q` (float, default `0.75`): Scaling denominator.
  - `features` (list of strings, default `["obim", "darex", "emr"]`).

### `model_stock`
Geometric angle consensus:
Calculates pairwise cosine similarities between source deltas and computes optimal scalar $\gamma$:
$$\gamma = \frac{K \bar{c}}{1 + (K-1)\bar{c}}$$
- **When to use:** Merging 3+ fine-tunes of the same base model.

### `sce` (Softmax Certainty Election)
Applies elementwise softmax across source delta magnitudes:
$$W_{\text{merged}} = W_{\text{base}} + \sum_{i=1}^K \text{softmax}(|\delta|)_i \cdot \delta_i$$

### `karcher` (Karcher Mean / Riemannian Barycenter)
Computes the true geometric mean on the unit hypersphere manifold via Riemannian gradient descent. Highly effective when combining 3 or more models without euclidean distortion.

### `nuslerp` (NuSLERP on Task Deltas)
Spherical interpolation of task deltas ($W - W_{\text{base}}$) between exactly two models, with collinear-branch handling and a clamped interpolation factor. More than two models raises an error.

### `nearswap`
Blends the base and one source tensor per element, where the interpolation weight is `clamp(t / |W_base - W_src|, 0, 1)`. Large deltas keep the base value, near-equal values take the source.

### `passthrough`
Copies the first source tensor (or the base when there is none) unchanged. Useful with `skip_patterns` and slicing configs.

---

## 2. Full YAML Configuration Examples

### Example A: Standard Task Arithmetic / DARE-TIES Merge
```yaml
merge_method: dare_ties
base_model: meta-llama/Llama-3.2-1B
models:
  - model: meta-llama/Llama-3.2-1B-Instruct
    parameters:
      weight: 0.6
      density: 0.5
  - model: meta-llama/Llama-3.2-1B
    parameters:
      weight: 0.4
      density: 0.5
dtype: bfloat16
ignore_vision: true
```

### Example B: Advanced Multi-Model OmniMerge v2
```yaml
merge_method: omnimerge_v2
base_model: Qwen/Qwen2.5-7B
models:
  - model: Qwen/Qwen2.5-Coder-7B-Instruct
    weight: 0.5
    density: 0.6
  - model: deepseek-ai/DeepSeek-R1-Distill-Qwen-7B
    weight: 0.5
    density: 0.6
parameters:
  darex_q: 0.75
  features: ["obim", "darex", "emr"]
dtype: bfloat16
ignore_vision: true
skip_patterns:
  - "mlp.gate_proj"
  - "mlp.up_proj"
  - "mlp.down_proj"
chunk_size_bytes: 2000000000
device: auto
```

---

## 3. GGUF Direct Merging
PolyMerge can merge pre-quantized models (e.g. Q4_K_M or Q8_0) directly into a
final GGUF file. The engine is CPU-only, dequantizes each tensor to FP32 in
memory, merges it, and writes **F16 by default**:
```python
from polymerge.engine_gguf import GGUFMergeEngine

engine = GGUFMergeEngine(
    base_gguf="model_base.Q8_0.gguf",
    source_ggufs=["model_a.Q8_0.gguf", "model_b.Q8_0.gguf"],
    weights=[0.5, 0.5],
    densities=[0.7, 0.7],
    merge_method="linear",
    out_dtype="float16",   # or "float32" (2x output size)
)
engine.merge_to_gguf("merged_model.F16.gguf")
```
The output inherits the base file's `general.architecture` and its KV metadata
(tokenizer, hyperparameters, chat template) on a best-effort basis. The GGUF
writer spools tensors to a temporary file (`use_temp_file=True`), so peak RAM is
the merge working set, not the whole output. Run `QuantizerTool.quantize_gguf`
afterwards to produce the final Q4_K_M / Q8_0 file.

Disk sizing for a 35B model: five Q4_K_M inputs (~22 GB each) + F16 temp + F16
output ≈ 254 GB; quantizing the F16 file to Q4 adds another ~22 GB. Five
Q8_0 inputs (~35 GB each) need ≈ 319 GB peak. Without a base GGUF there is no
metadata to copy, so llama.cpp may refuse to load the result. Multimodal
`mmproj` GGUF files are separate and are not merged here; copy them manually.
