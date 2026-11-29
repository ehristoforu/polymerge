"""Speech (ASR/TTS) helpers: profile detection, component routing, audio-config checks."""

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

SPEECH_PROFILES = ("auto", "asr", "tts", "off")
SPEECH_COMPONENTS = (
    "encoder",
    "decoder",
    "audio_tower",
    "text_encoder",
    "language_model",
    "vocoder",
    "speaker",
    "other",
)

_ASR_TYPES = (
    "whisper", "wav2vec2", "hubert", "wavlm", "moonshine", "parakeet", "canary",
    "seamless", "voxtral", "qwen2_audio", "qwen2.5_omni", "qwen3_omni", "kyutai",
    "nemotron", "conformer", "rnnt", "ctc",
)
_TTS_TYPES = (
    "vits", "xtts", "cosyvoice", "f5", "kokoro", "styletts", "orpheus", "dia",
    "csm", "bark", "matcha", "piper", "fish", "spark", "indextts", "emojitts",
    "irodori", "vibevoice", "tts", "vocoder", "hifigan", "bigvgan", "periodwave",
)

# Order matters: the most specific components win before encoder/decoder.
_COMPONENT_PATTERNS: Sequence[Tuple[str, re.Pattern]] = (
    ("speaker", re.compile(r"(^|\.)(speaker_encoder|spk_encoder|speaker_embedding|spk_embed|xvector|campplus)", re.I)),
    ("vocoder", re.compile(r"(^|\.)(vocoder|hifigan|bigvgan|periodwave|waveform|generator)\.", re.I)),
    ("audio_tower", re.compile(r"(^|\.)(audio_tower|audio_encoder|speech_encoder|whisper_encoder|acoustic_encoder)\.", re.I)),
    ("text_encoder", re.compile(r"(^|\.)(text_encoder|text_enc|phoneme_encoder|phone_encoder|text_embedding)\.", re.I)),
    ("language_model", re.compile(r"(^|\.)(language_model|llm|text_model)\.", re.I)),
    ("encoder", re.compile(r"(^|\.)encoder\.(layers|block|blocks|conv|embed|layernorm)", re.I)),
    ("decoder", re.compile(r"(^|\.)decoder\.(layers|block|blocks|embed|conv|layernorm)", re.I)),
)


def detect_speech_profile(model_dir: Path, tensor_names: Optional[Iterable[str]] = None) -> str:
    """Return 'asr', 'tts' or 'off' for a checkpoint."""
    cfg_path = Path(model_dir) / "config.json"
    model_type = ""
    architectures: List[str] = []
    if cfg_path.exists():
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
            model_type = str(cfg.get("model_type", "")).lower()
            architectures = [str(a).lower() for a in cfg.get("architectures", [])]
        except Exception:
            pass

    haystack = " ".join([model_type, *architectures])
    if any(t in haystack for t in _TTS_TYPES):
        return "tts"
    if any(t in haystack for t in _ASR_TYPES):
        return "asr"

    names = list(tensor_names or [])
    if names:
        joined = " ".join(names[:200])
        if re.search(r"(^|\.)(vocoder|hifigan|bigvgan|periodwave)\.", joined, re.I):
            return "tts"
        if "encoder.conv1." in joined and "decoder.embed_tokens." in joined:
            return "asr"
        if re.search(r"(^|\.)(audio_tower|speech_encoder)\.", joined, re.I):
            return "asr"
    return "off"


def component_of(tensor_name: str) -> str:
    for component, pattern in _COMPONENT_PATTERNS:
        if pattern.search(tensor_name):
            return component
    return "other"


def validate_speech_models(base_dir: Path, source_dirs: Sequence[Path]) -> List[str]:
    """Compare audio-relevant config fields and return human-readable warnings."""
    warnings: List[str] = []
    keys = (
        "sample_rate", "n_mels", "num_mel_bins", "vocab_size", "num_speakers",
        "hidden_size", "encoder_layers", "decoder_layers", "num_hidden_layers",
        "mel_channels", "sampling_rate",
    )

    def _load(directory: Path) -> dict:
        path = Path(directory) / "config.json"
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    base_cfg = _load(base_dir)
    for source in source_dirs:
        cfg = _load(source)
        for key in keys:
            if key in base_cfg and key in cfg and base_cfg[key] != cfg[key]:
                warnings.append(
                    f"{source.name}: {key}={cfg[key]!r} differs from base {base_cfg[key]!r}"
                )
        preproc = Path(source) / "preprocessor_config.json"
        base_preproc = Path(base_dir) / "preprocessor_config.json"
        if preproc.exists() and base_preproc.exists():
            try:
                a = json.loads(base_preproc.read_text(encoding="utf-8"))
                b = json.loads(preproc.read_text(encoding="utf-8"))
                for key in ("sampling_rate", "n_mels", "feature_size", "hop_length"):
                    if key in a and key in b and a[key] != b[key]:
                        warnings.append(
                            f"{source.name}: preprocessor {key}={b[key]!r} differs from base {a[key]!r}"
                        )
            except Exception:
                pass
    return warnings


def speech_component_weights(component: Optional[str], mapping: Dict[str, float]) -> float:
    if component is None:
        return 1.0
    return float(mapping.get(component, 1.0))
