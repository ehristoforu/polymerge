# Contributing to PolyMerge

Thanks for helping. PolyMerge is a tensor-level model merging engine for LLM,
ASR and TTS checkpoints.

## Setup

```bash
git clone https://github.com/ehristoforu/polymerge.git
cd polymerge
python -m venv .venv
source .venv/bin/activate
pip install -e ".[all]"
pip install pytest pytest-cov
```

Python 3.9+ is supported. CI runs on 3.9–3.12.

## Tests

```bash
python -m pytest tests -q
PYTHONPATH=. python -m unittest discover tests -q
```

The real-GGUF test is skipped unless the optional `gguf` dependency is
installed (`pip install -e ".[gguf]"`). Tests must not download model weights;
use tiny generated SafeTensors in temporary directories.

## Pull requests

- Keep changes focused; include a regression test for every bug fix.
- Do not add model weights, `.gguf`, `.safetensors`, datasets, API tokens or
  large generated output. `examples/` is intentionally gitignored.
- Update `README.md` / `docs/` when user-facing behavior changes.
- Run `python -m compileall polymerge tests benchmarks` and `git diff --check`.
- New merge methods: implement in `polymerge/methods/`, register in
  `METHODS_REGISTRY`, add a numeric test with a fixed seed.
- New architectures: prefer tensor-name/profile support in `speech.py` or
  `moe.py` over architecture-specific forks; fail fast when a layout is
  unsupported instead of writing a silently broken checkpoint.

## Commit style

Conventional commits are appreciated: `feat:`, `fix:`, `docs:`, `test:`,
`chore:`.

## Security

Please do not open public issues for vulnerabilities. See `SECURITY.md`.
