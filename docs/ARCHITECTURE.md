# PolyMerge Documentation

## Overview
PolyMerge provides unified architecture-agnostic model merging across PyTorch Safetensors and GGUF quantized formats.

### Core Components
- `polymerge.filter.TensorFilter`: Regex-based layer filtering. Excludes vision encoders (`visual.*`, `vision_tower.*`, `mm_projector.*`) and keeps the base tensor unchanged for names matched by `skip_patterns`.
- `polymerge.methods`: Pure math implementations of state-of-the-art model merging methods.
- `polymerge.io`: Streamed chunked I/O handlers for Safetensors (`SafetensorsReader`, `SafetensorsWriter`) and GGUF files (`GGUFReaderWrapper`, `GGUFWriterWrapper`).
- `polymerge.io.metadata`: Shared copy of tokenizer/config files, vision-config sanitization (used by merge, prune, MoE, LoRA, slicing) and FP8 quantization-hint removal.
- `polymerge.engine.MergeEngine`: Direct and staged pipeline coordinator with RAM/VRAM optimization. Stochastic methods are seeded from `seed` (default 42). Staged intermediates are written to `<output>_stages/` and deleted on success.
- Merge methods process deltas in 4M-element chunks, so TIES/DELLA/OmniMerge/SCE/ModelStock never allocate an `N x tensor` stack.

### Supported Merge Methods
| Method | Description | Base Model Required |
|---|---|---|
| `linear` | Weighted linear interpolation | No |
| `slerp` | Spherical linear interpolation between two models | No |
| `nuslerp` | Spherical interpolation on task deltas (two models) | No |
| `karcher` | Riemannian barycenter for 3+ models | No |
| `nearswap` | Delta-proximity local swap between base and one source | Yes |
| `task_arithmetic` | Task vector addition ($W_b + \lambda \sum \tau_i$) | Yes |
| `ties` / `dare_ties` | DARE Bernoulli drop + TIES sign consensus & election | Yes |
| `della` | Magnitude-proportional drop (MAGPRUNE) + sign consensus | Yes |
| `omnimerge_v2` | OBIM top-$k$ + DAREx $1/q$ rescaling + EMR max-abs election | Yes |
| `model_stock` | Geometric weight averaging using pairwise angle consensus | Yes |
| `sce` | Softmax Certainty Election | Yes |
| `passthrough` | Passes through layers without alteration | No |

### Configuration Reference (YAML)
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
seed: 42
revision: main  # optional HF revision pin
speech_profile: auto
speech_components: [encoder, decoder]
component_weights:
  encoder: 0.7
```

`weight` must be finite and `density` must be in `(0, 1]`; invalid values raise
at config load time instead of producing a silently corrupted checkpoint.
For Qwen3.5/3.6 VLM inputs with `ignore_vision`, the engine flattens `text_config`
and renames `model.language_model.*` to `model.*` so the text-only class loads.
GGUF metadata is copied verbatim (scalars and arrays) and the writer spools
tensors to disk.
