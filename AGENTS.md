# AGENTS.md

Instructions for AI coding agents working on PolyMerge. Read this before editing;
`docs/ARCHITECTURE.md` and `README.md` are the human-facing sources of truth.

## What this project is

PolyMerge is a tensor-level model merging, upcycling and pruning engine for
language, ASR and TTS checkpoints. It streams SafeTensors/GGUF tensors and never
instantiates Hugging Face model classes. Merge methods are pure tensor math.

The project is Python 3.9+ and intentionally dependency-light: PyTorch,
safetensors, numpy, PyYAML, rich, huggingface-hub. Optional: `gguf`,
`hf-transfer`, `hf-xet`, `torch_xla`.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[all]"          # includes gguf/hf extras
pip install pytest pytest-cov
```

Always use a virtualenv. Do not install model weights or datasets into the repo.

## Tests

```bash
python -m pytest tests -q
PYTHONPATH=. python -m unittest discover tests -q
python -m compileall -q polymerge tests benchmarks
```

- CI runs both pytest and unittest discovery on Python 3.9–3.12, plus a
  package-build job.
- The real-GGUF test is skipped unless `gguf` is installed. Do not make it a
  hard requirement for unrelated work.
- Tests must use tiny generated SafeTensors in `tempfile.TemporaryDirectory()`.
  Never download models, call the network, or require a GPU/TPU.
- Every bug fix needs a regression test that fails before the fix.
- Numeric merge tests must use a fixed seed and assert finite values.
- Run the whole suite before declaring work done.

## Repository map

- `polymerge/engine.py` — direct and staged merge pipeline, streaming loop,
  component/speech routing, FP8 dequant, output metadata.
- `polymerge/methods/` — merge algorithms; `validation.py` enforces matching
  tensor/weight/density lists. Register new methods in `METHODS_REGISTRY`.
- `polymerge/io/safetensors_io.py` — reader/writer, sharding, `.polymerge_tmp`
  staging and `.polymerge_output` marker.
- `polymerge/io/gguf_io.py`, `engine_gguf.py` — GGUF read/dequant/merge; writer
  spools tensors with `use_temp_file=True`.
- `polymerge/speech.py` — ASR/TTS profile detection, component routing,
  audio-config validation.
- `polymerge/speech_moe.py` — experimental generic FFN-to-MoE upcycling.
- `polymerge/moe.py` — text-backbone dense-to-MoE assembly.
- `polymerge/prune.py`, `slicer.py`, `lora.py`, `tokenizer.py`, `audit.py`,
  `evolve.py`, `publisher.py`, `quantizer.py` — tooling modes.
- `docs/` — architecture, CLI, methods, speech, pruning, slicing, LoRA,
  tokenizer, hardware.
- `examples_configs/` — public YAML/CLI recipes. `examples/` is gitignored
  reference material; never commit it or depend on it at runtime.
- `benchmarks/model_benchmarks.py` — analytical benchmark model, not a measured
  run. Keep README/charts consistent with it.
- `notebooks/` — Colab recipes; keep JSON valid and code cells compilable.

## Non-negotiable invariants

1. **Stream, never materialise a whole model.** Keep one tensor (or a bounded
   chunk) in flight. Delta methods must stay chunked; no `torch.stack` over all
   sources for full tensors.
2. **Fail fast on unknown layouts.** Never silently write a checkpoint with
   dropped experts, renamed configs, stale indexes or raw-cast FP8. A clear
   `ValueError`/`NotImplementedError` is better than a broken model.
3. **Never delete user inputs.** The output directory must differ from every
   input directory. Only clean old outputs when `.polymerge_output` marks the
   directory as ours.
4. **Validate public inputs** — config values, tensor/weight list lengths,
   density in `(0, 1]`, finite values after dtype casts, FFN/expert shapes.
5. **Preserve determinism.** Stochastic methods are driven by `seed` plus a
   per-tensor tag. Do not use unseeded global randomness.
6. **Keep outputs loadable.** When an architecture needs a different config or
   tensor layout (Qwen3.5/3.6 text-only, MoE, GGUF), update both weights and
   config consistently, or refuse the operation.
7. **No model classes, no `trust_remote_code`.** Tensor names and config JSON
   only.

## Coding rules

- Python 3.9 compatible: no `X | Y` type unions, no `match`, no
  `str.removeprefix`. Use `Optional[...]`/`Union[...]`.
- No new runtime dependencies without discussion; optional features belong in
  `[project.optional-dependencies]` and must degrade gracefully.
- Prefer existing helpers (`io/metadata.py`, `config.py`, `filter.py`) over
  duplicate config/metadata code.
- Every `config.json` edit goes through `edit_config`; every model metadata copy
  goes through `copy_model_metadata` with explicit `overwrite_config` when needed.
- Keep public CLI and YAML behavior documented. New flags need help text,
  validation and at least one test.
- Comments explain non-obvious invariants ("why"), not line-by-line behavior.
- Do not add dead flags, unused config fields or speculative abstractions.
- Clean up unused imports; `pyflakes polymerge tests benchmarks` should stay
  clean except intentional optional-import guards.

## Architecture-specific rules

- **Qwen3.5/3.6 VLM** (`model_type` starts `qwen3_5`/`qwen3_6`): text tower is
  `model.language_model.*`; experts are fused `experts.gate_up_proj` /
  `experts.down_proj`. With `ignore_vision`, flatten `text_config` and rename
  `model.language_model.*` → `model.*`. Never demote the architecture without
  renaming tensors.
- **Qwen3.5/3.6 MoE pruning**: slice fused experts on dimension 0; never drop
  them because their projection names are not numeric.
- **Text MoE upcycling**: supported targets are `mixtral`, `qwen` (Qwen2/2.5),
  `deepseek`, `gigachat4`. Qwen3.5/3.6 fused experts and Gemma config templates
  are intentionally rejected.
- **Speech MoE**: the `.moe.*` layout requires a custom MoE-aware modeling class.
  Do not claim it is loadable by stock Transformers.
- **Slicer/pruner**: support `model.layers.*` and
  `model.language_model.layers.*`; remap `layer_types`, `mlp_only_layers`,
  `first_k_dense_replace`; keep `mtp.*` copied unless converting to text-only.
- **GGUF**: CPU-only; output defaults to F16; metadata copy must preserve scalar
  and array types; spool to disk, not `/tmp` tmpfs.
- **FP8**: support scalar, per-row, per-column and block scales; raise on
  unknown layouts or missing `_scale_inv`.
- **Tokenizer**: vocab tensor detection is suffix-based; tokenizer files are
  copied unchanged and truncation must be smaller than the current vocab.

## Docs and public surface

Update these when behavior changes:

- `README.md` — quick start, feature matrix, benchmarks wording.
- `docs/` — relevant guide; add a new file if a whole subsystem is new.
- `examples_configs/` — runnable YAML/CLI recipes.
- `notebooks/PolyMerge_Interactive_Colab.ipynb` — keep recipe cells and exec
  branches in sync; validate JSON and Python cells.
- `ACKNOWLEDGEMENTS.md` — upstream projects/papers; keep links checked.
- `CITATION.cff` — no version pin; keep schema-valid for GitHub.
- `pyproject.toml` — version, extras, URLs, classifiers.

Do not add a CHANGELOG unless explicitly requested.

## Git and pull requests

- Do not run `git`, `gh`, change remotes, commit, tag, push or force-push unless
  the user explicitly asks.
- When asked, use Conventional Commits: `feat:`, `fix:`, `docs:`, `test:`,
  `chore:`.
- PR titles: short imperative summary. PR body: what changed, tests run,
  user-visible behavior, risks.
- Never commit weights (`.safetensors`, `.gguf`), datasets, secrets, tokens,
  generated output, `examples/`, `build/`, `dist/` or caches.
- Do not rewrite published history or move tags without explicit approval.

## Security

- Only SafeTensors/GGUF; no pickle loading, no remote code execution.
- Pin `revision` in configs for reproducible downloads when available.
- Do not log tokens, private repo URLs or proprietary checkpoints.
- Validate paths before writing; output must never overlap inputs.
- Report vulnerabilities via GitHub Security Advisories, not public issues.

## Known limitations (do not regress into pretending they work)

- Cross-architecture merging (Whisper ↔ Llama, TTS ↔ ASR) is unsupported.
- `out_format` is SafeTensors only.
- Dense pruning and slicing need contiguous transformer layer indices.
- OBIM/DELLA use a global top-k over a full tensor; this is memory-heavy.
- TPU support exists via `torch_xla` but is not covered by CI.
- Speech MoE weights need matching modeling code.
- Benchmarks are analytical estimates, not measured runs.
