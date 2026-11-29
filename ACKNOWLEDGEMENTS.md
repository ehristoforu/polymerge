# Acknowledgements & Credits

PolyMerge builds on the open-source model-merging and speech communities. The projects below were used as reference implementations or algorithm sources;
no third-party model weights are redistributed in this repository. Links were
checked on 2026-11-29.

---

## 1. [OmniMergeKit](https://github.com/mann1x/omnimergekit) — Federico Calpini (mann1x)
- **Contribution:** Tensor-level streaming merge paradigm without instantiating
  Hugging Face model classes; **Omnimerge v2** (OBIM top-k masking, DAREx
  `1/q` rescaling, EMR election); Soft-Transfer Router Recovery (T18); REAP
  expert pruning.
- **License:** MIT.
- **Used in:** `polymerge/methods` (`omnimerge_v2`), `polymerge/prune.py`,
  streaming architecture.

## 2. [MergeKit](https://github.com/arcee-ai/mergekit) — Arcee AI / Charles Goddard
- **Contribution:** Standardized YAML merge specs; task arithmetic, TIES, DARE,
  SLERP, Model Stock, Karcher, nearswap, NuSLERP; layer slicing and MoE upcycling
  ideas.
- **License:** LGPL-3.0-only.
- **Used in:** merge-method semantics, config design, `polymerge/moe.py`.

## 3. [MergeKitty](https://github.com/allura-org/mergekitty) — Allura / fizz~
- **Contribution:** Out-of-core merge toolkit, LoRA adapter merging, LayerShuffle
  and tokensurgeon utilities.
- **License:** LGPL-3.0-or-later.
- **Used in:** adapter handling and memory-conscious merge patterns.

## 4. [Mergoo](https://github.com/Leeroo-AI) — Leeroo AI
- **Contribution:** Early dense-to-MoE composition for Llama/Mistral and safe
  saving of multi-expert checkpoints.
- **License:** LGPL-3.0.
- **Status:** the original `Leeroo-AI/mergoo` repository is no longer publicly
  reachable; the project was used as a research reference.

## 5. [MergeUI](https://github.com/naskio/mergeui) — Mehdi Nassim Khodja (naskio)
- **Contribution:** Visual merge graphs and a web UI paradigm for composing
  merge recipes.
- **License:** Apache-2.0.
- **Used in:** config/graph ergonomics and documentation inspiration.

## 6. [PruneMe](https://github.com/arcee-ai/PruneMe) — Arcee AI
- **Contribution:** Layer pruning by inter-block similarity, based on
  *The Unreasonable Ineffectiveness of the Deeper Layers* (Gromov et al.,
  [arXiv:2403.17887](https://arxiv.org/abs/2403.17887)).
- **License:** no explicit license file in the snapshot; repository code was
  used as a reference, not redistributed.
- **Used in:** `polymerge/prune.py` dense-layer scoring.

## 7. [MergeWhisper](https://github.com/Miamoto/mergewhisper) — Carlos Carvalho, Francisco Teixeira, Thomas Rolland, Alberto Abad
- **Contribution:** Whisper/ASR merging, speech tag-along metadata
  (`preprocessor_config.json`, `normalizer.json`) and TSV-M variants.
- **Paper:** *Exploring the potential and limitations of Model Merging for
  Multi-Domain Adaptation in ASR*,
  [arXiv:2603.05354](https://arxiv.org/abs/2603.05354), Interspeech 2026.
- **License:** LGPL-3.0-only.
- **Used in:** `polymerge/speech.py`, ASR examples and docs.

## 8. [model-merge-tts](https://github.com/muramasa2/model-merge-tts) — Masato Murata, Koichi Miyazaki, Tomoki Koriyama (CyberAgent)
- **Contribution:** TTS attribute interpolation (speaker, emotion, style) by
  weight averaging of TTS checkpoints.
- **Paper/demo:** *An Attribute Interpolation Method in Speech Synthesis by
  Model Merging*,
  [Interspeech 2024](https://www.isca-archive.org/interspeech_2024/murata24_interspeech.html),
  [audio demo](https://muramasa2.github.io/model-merge-tts/).
- **License:** no explicit license file in the snapshot; used as a research
  reference.
- **Used in:** `docs/SPEECH.md`, TTS examples.

## 9. [Emoji-TTS / Irodori-TTS](https://github.com/iron-mukakin/Emoji-TTS) — Aratako, iron-mukakin
- **Contribution:** Flow-matching TTS reference, codec/tokenizer handling and
  LoRA merge patterns for speech synthesis.
- **Model:** [Aratako/Irodori-TTS-500M-v3](https://huggingface.co/Aratako/Irodori-TTS-500M-v3).
- **License:** MIT.
- **Used in:** TTS tensor-layout assumptions and speech examples.

---

## Research papers & methods cited

- **DARE:** *Language Models are Super Mario: Absorbing Abilities from
  Homologous Models as a Free Lunch* (Yu et al., 2023).
- **TIES-Merging:** *Resolving Interference When Merging Models*
  (Yadav et al., 2023).
- **Model Stock:** *Model Stock: All We Need Is just a Few Fine-Tuned Models*
  (Jang et al., 2024).
- **DELLA:** *DELLA-Merging: Reducing Interference in Model Merging through
  Magnitude-Proportional Trimming* (2024).
- **Speech-FT:** *Merging Pre-trained and Fine-Tuned Speech Representation
  Models for Cross-Task Generalization* (Lin et al., 2025),
  [arXiv:2502.12672](https://arxiv.org/abs/2502.12672).
- **UME:** *Upcycling Mixture-of-Experts for Scalable and Efficient Automatic
  Speech Recognition* (Fu et al., 2024),
  [arXiv:2412.17507](https://arxiv.org/abs/2412.17507).
- **Whisper MoE upcycling:** *Upcycling Pretrained Transformers into
  Mixture-of-Experts for Multilingual Speech Recognition* (Shinayama et al.,
  Interspeech 2026),
  [ISCA](https://www.isca-archive.org/interspeech_2026/shinayama26_interspeech.html).
- **DeepSeekMoE & Mixtral:** architectural foundations for fine-grained routing
  and shared experts.
- **LoRA:** *LoRA: Low-Rank Adaptation of Large Language Models* (Hu et al.,
  2021).
