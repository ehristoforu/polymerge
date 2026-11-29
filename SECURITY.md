# Security Policy

## Supported versions

Security fixes are applied to the latest released version.

## Reporting a vulnerability

Use GitHub Security Advisories ("Report a vulnerability") on the repository.
Do not disclose tokens, model credentials, private repository URLs or
proprietary checkpoints in a public issue.

## Scope

PolyMerge reads local tensors and optional Hugging Face repositories. It does not
execute model code (`trust_remote_code` is never used). Reports about malicious
checkpoints, path traversal, unsafe archive extraction, secret leakage in logs,
or dependency confusion are in scope.

## Safe usage

- Pin `revision` in merge configs for reproducible remote downloads.
- Do not merge untrusted pickled checkpoints; use SafeTensors/GGUF.
- Review GGUF metadata from third-party files before loading them in llama.cpp.
