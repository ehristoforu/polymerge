# CLI & UI Reference

## 1. CLI Commands Quick Reference

```bash
# 1. Standard YAML Merge
polymerge config.yaml -o ./merged_model

# 2. Assemble MoE from Dense models
polymerge moe_config.yaml -o ./assembled_moe --moe

# 2b. Upcycle ASR/TTS FFN blocks into MoE (experimental)
polymerge speech_moe.yaml -o ./speech_moe --speech-moe

# 3. Layer Slicing / Frankenmerging
polymerge slice_config.yaml -o ./frankenmerged_model --slices

# 4. Extract LoRA Adapter via SVD
polymerge --extract-lora --base /path/base --tuned /path/tuned -o ./my_lora --rank 16 --alpha 32

# 5. Bake LoRA into Base Model
polymerge --merge-lora --base /path/base --adapter ./my_lora -o ./baked_model

# 6. Merge Multiple LoRA Adapters
polymerge --merge-adapters --adapters ./math_lora ./code_lora --weights 0.6 0.4 -o ./combined_lora

# 7. Dense Layer Pruning (Local Healing)
polymerge --prune-dense --base /path/model -o ./pruned_model --drop-fraction 0.2

# 8. MoE Expert Pruning (Soft-Transfer Recovery)
polymerge --prune-moe --base /path/gemma-4 -o ./gemma_64e --target-experts 64 --alpha 0.3

# 9. Vocabulary Alignment
polymerge --align-vocab --base /path/base --models /path/m1 /path/m2 -o ./aligned_base

# 10. Model Sanity Audit (NaN/Inf & Router Degeneracy)
polymerge --audit --base /path/to/model

# 11. GGUF merge / post-quantization (Python API)
#     polymerge.engine_gguf.GGUFMergeEngine  +  polymerge.quantizer.QuantizerTool

# 12. Publish directly to Hugging Face Hub
polymerge --push-to-hub username/my-merged-model -o ./merged_model

# 13. Merge ASR/TTS with speech-aware components
polymerge examples_configs/12_asr_whisper_domain_merge.yaml -o ./whisper-merged
polymerge examples_configs/13_tts_attribute_merge.yaml -o ./tts-merged

# 14. Truncate a bloated vocabulary
polymerge --truncate-vocab 128000 --base /path/to/bloated_model -o ./truncated

# 15. Show Help & Guide
polymerge --help
```

### Global flags

| Flag | Default | Description |
|---|---|---|
| `--device` | `auto` | `auto`, `cpu`, `cuda`, `tpu` |
| `--chunk-size` | `2000000000` | Max safetensors shard size in bytes |
| `--seed` | `42` (config) | Seed for DARE/DELLA/OmniMerge/MoE random masks |
| `--no-vision-filter` | off | Keep vision / multimodal encoder layers |
| `--pad-multiple` | `64` | Pad aligned vocabulary to a multiple of N |
| `--drop-fraction` | `0.2` | Dense pruning fraction, must be in `(0, 1)` |
| `--drop-layers` | auto | Explicit dense layer indices to drop |
| `--target-experts` | `64` | MoE experts to keep (must be `1..n_experts-1`) |
| `--alpha` | `32.0` | LoRA alpha / MoE router soft-transfer factor |
| `--rank` | `16` | LoRA extraction rank |
| `--speech-moe` | off | Upcycle ASR/TTS FFN blocks into generic `.moe.*` blocks |

Only `out_format: safetensors` is implemented; any other value is rejected at config load. Every merge method is available in the standard merge mode: `linear`, `slerp`,
`nuslerp`, `karcher`, `nearswap`, `task_arithmetic`, `ties`, `dare_ties`,
`della`, `omnimerge_v2`, `model_stock`, `sce`, `passthrough` (13 total).
`slerp` and `nuslerp` accept exactly two models; use `karcher` for 3+.

---

## 2. Interactive Google Colab & Kaggle Notebook

PolyMerge includes a graphical UI notebook for Google Colab and Kaggle located at:
[`notebooks/PolyMerge_Interactive_Colab.ipynb`](../notebooks/PolyMerge_Interactive_Colab.ipynb).

### Features:
- Colab form cells with ready-to-run recipes (DARE-TIES, OmniMerge v2, MoE upcycling, slicing, pruning).
- Editable YAML config cell: methods, weights, densities and DAREx parameters are changed in text, not sliders.
- Vision / multimodal filtering is controlled by `ignore_vision` in the same YAML config.
- Real-time animated progress bars and tables via `rich`.
