# ASR & TTS Model Merging

PolyMerge merges speech models at the tensor level. Any ASR or TTS checkpoint in
SafeTensors can be merged when the checkpoints share the same architecture and
tensor names. No model classes are instantiated.

## 1. Supported families

ASR (encoder / encoder-decoder / speech-LLM):

- Whisper, Distil-Whisper, faster-whisper exports
- wav2vec2, HuBERT, WavLM, data2vec-audio
- Moonshine, Parakeet, Canary, NeMo Conformer/RNNT/CTC exports
- SeamlessM4T, Voxtral, Qwen2-Audio / Qwen3-Omni, Kyutai STT

TTS / vocoders:

- VITS, XTTS, CosyVoice, F5-TTS, Kokoro, StyleTTS2
- Orpheus, Dia, Sesame CSM, Bark, Matcha, Piper
- Fish Speech, Spark-TTS, IndexTTS, emoji/irodori-style TTS
- HiFi-GAN / BigVGAN / PeriodWave vocoders

Support is tensor-level: if the architecture and keys match, merge works. If a
model stores codec/vocoder weights in a nested subfolder or a separate
repository, merge the main checkpoint and copy the codec manually.

## 2. Speech-aware merge config

```yaml
merge_method: task_arithmetic
base_model: openai/whisper-small
models:
  - model: your-org/whisper-small-domain-a
    weight: 0.6
  - model: your-org/whisper-small-domain-b
    weight: 0.4
speech_profile: asr          # auto | asr | tts | off
speech_components: [encoder, decoder]
component_weights:
  encoder: 0.7
  decoder: 1.0
dtype: bfloat16
```

`speech_profile: auto` (default) detects ASR/TTS from `config.json`
(`model_type` / `architectures`) and falls back to tensor-name heuristics.

`speech_components` restricts which parts are merged. Tensors in other
components are copied from the base model, which is useful for keeping a shared
vocoder, codec, speaker encoder or audio tower frozen:

- `encoder`, `decoder`
- `audio_tower`, `text_encoder`, `language_model`
- `vocoder`, `speaker`, `other`

`component_weights` multiplies the per-model weight for a component. It is
applied before method normalization, so `task_arithmetic`, `dare_ties` and
`della` respond differently from `linear` (which renormalizes weights).

Audio metadata is copied from the base: `config.json`,
`preprocessor_config.json`, `processor_config.json`, `normalizer.json`,
tokenizer files and `*.txt`/`*.model`. Audio-config mismatches (sample rate,
`n_mels`, feature size, vocab size, layer counts) are reported as warnings.

## 3. Merge recipes

### Domain/language ASR

```bash
polymerge examples_configs/12_asr_whisper_domain_merge.yaml -o ./whisper-merged
```

Task arithmetic on the encoder + decoder merges domain/language specializations
while the base keeps general acoustic knowledge.

### TTS attribute interpolation

```bash
polymerge examples_configs/13_tts_attribute_merge.yaml -o ./tts-merged
```

Linear interpolation of TTS checkpoints produces intermediate speaker, emotion
or style attributes (Murata et al., Interspeech 2024). Keep `vocoder` and
`speaker` outside `speech_components` so only the acoustic model is blended.

### Tokenizer/vocab mismatch

Use the existing tools before merging:

```bash
polymerge --align-vocab --base base-tts --models tts-a tts-b -o aligned-base --pad-multiple 64
polymerge --truncate-vocab 128000 --base aligned-base -o truncated-base
```

Then point `base_model` at the aligned/truncated directory.

## 4. Speech MoE upcycling (experimental)

Dense ASR/TTS FFNs can be expanded into sparse experts, following UME
(arXiv:2412.17507), Switch-style FFN upcycling for multilingual ASR, and
MERaLiON-style speech MoE work. Whisper decoder-only FFN upcycling is the
best-studied configuration; TTS decoder/DiT blocks also work structurally.

```bash
polymerge examples_configs/14_asr_whisper_speech_moe.yaml -o ./whisper-moe --speech-moe
```

Config:

```yaml
base_model: openai/whisper-small
models: [your-org/whisper-a, your-org/whisper-b]  # optional; empty = copy base
include: [decoder]      # encoder | decoder | audio_tower | ...
num_experts: 2
top_k: 1
gate_mode: uniform_random
seed: 42
```

For every detected FFN block (`fc1/fc2`, `w1/w2/w3`,
`gate_proj/up_proj/down_proj`, `linear1/linear2`) the assembler writes:

```text
<block>.moe.gate.weight
<block>.moe.experts.{e}.<projection>.weight
```

plus `polymerge_speech_moe.json` and config fields `num_local_experts`,
`num_experts_per_tok`, `moe_top_k`.

**Runtime requirement:** stock Transformers `WhisperForConditionalGeneration`
and most TTS classes do not read the `.moe.*` layout. This exporter produces
weights + a manifest; you need a MoE-aware modeling block (or train a small
adapter) to run it. For LLM-backed speech models whose text decoder is a
standard Qwen/Mixtral-style transformer, use the regular `--moe` mode with
`target_format: qwen` / `mixtral` instead.

If no expert models are supplied, all experts are copies of the base FFN. That
is a valid starting point for continued expert training (experts are identical,
so routing is symmetric until fine-tuned).

## 5. Memory and validation

Speech merges stream tensor-by-tensor like LLM merges; RAM is bounded by the
largest tensor and the number of sources. Audio models are usually much smaller
than 8B LLMs, so CPU merging is practical. Use `--device cuda` for large
speech-LLMs.

After merging run:

```bash
polymerge --audit --base ./whisper-merged
```

Check NaN/Inf, then verify WER/CER for ASR or speaker similarity/MOS for TTS.

## 6. Limitations

- Different architectures (e.g. Whisper → Parakeet) cannot be merged.
- Different sample rates / mel bins / codec vocabularies need preprocessing
  conversion first; PolyMerge warns but does not resample audio or re-encode.
- Vocoder/codec subfolders are not merged automatically.
- Speech MoE output is not loadable without matching modeling code (see above).
