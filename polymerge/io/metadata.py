import json
import shutil
from pathlib import Path
from typing import Callable, Optional

METADATA_PATTERNS = ["*.json", "*.txt", "*.model", "tokenizer*"]


def copy_model_metadata(
    source_dir: Path,
    out_path: Path,
    include_config: bool = True,
    overwrite_config: bool = False,
):
    """Copy tokenizer / generation config files next to the merged weights."""
    out_path.mkdir(parents=True, exist_ok=True)
    for pattern in METADATA_PATTERNS:
        for f in source_dir.glob(pattern):
            if f.name.endswith(".safetensors.index.json") or f.name.endswith(".safetensors"):
                continue
            if not include_config and f.name == "config.json":
                continue
            dest = out_path / f.name
            if dest.exists() and not (overwrite_config and f.name == "config.json"):
                continue
            shutil.copy2(f, dest)


def edit_config(out_path: Path, mutator: Callable[[dict], None]) -> Optional[dict]:
    """Load config.json, mutate it, write it back. Returns None when absent."""
    cfg_path = out_path / "config.json"
    if not cfg_path.exists():
        return None
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    mutator(cfg)
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    return cfg


QWEN35_TEXT_PREFIX = "model.language_model."


def is_qwen35_multimodal(model_dir: Path) -> bool:
    """True for Qwen3.5/3.6 VLM checkpoints whose text tower lives under language_model."""
    cfg_path = model_dir / "config.json"
    if not cfg_path.exists():
        return False
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    arch = " ".join(cfg.get("architectures", []))
    return "Qwen3_5Moe" in arch and isinstance(cfg.get("text_config"), dict)


def sanitize_vision_config(out_path: Path):
    """Drop vision metadata when visual weights were filtered out, so HF/vLLM load."""
    def _mutate(cfg: dict):
        if isinstance(cfg.get("text_config"), dict) and str(cfg.get("model_type", "")).startswith(("qwen3_5", "qwen3_6")):
            # Text-only class expects the text config at the root, not nested.
            text_cfg = dict(cfg["text_config"])
            for key in ("transformers_version", "torch_dtype", "attn_implementation"):
                if key in cfg and key not in text_cfg:
                    text_cfg[key] = cfg[key]
            text_cfg["architectures"] = ["Qwen3_5MoeForCausalLM"]
            cfg.clear()
            cfg.update(text_cfg)
            return

        if "vision_config" in cfg:
            del cfg["vision_config"]

        new_archs = []
        for arch in cfg.get("architectures", []):
            if "ConditionalGeneration" in arch or "VL" in arch or "Vision" in arch:
                if "Qwen2VL" in arch or "Qwen2_5_VL" in arch:
                    new_archs.append("Qwen2ForCausalLM")
                elif "Qwen3_5Moe" in arch:
                    new_archs.append("Qwen3_5MoeForCausalLM")
                elif "Llama" in arch:
                    new_archs.append("LlamaForCausalLM")
                else:
                    new_archs.append(arch.replace("ForConditionalGeneration", "ForCausalLM"))
            else:
                new_archs.append(arch)
        if "architectures" in cfg:
            cfg["architectures"] = new_archs

        m_type = cfg.get("model_type", "")
        if "vl" in m_type:
            cfg["model_type"] = m_type.replace("_vl", "").replace("-vl", "")

    edit_config(out_path, _mutate)


def strip_quantization_config(out_path: Path):
    """Remove FP8/quantization hints after dequantizing weights to a normal dtype."""
    def _mutate(cfg: dict):
        cfg.pop("quantization_config", None)
        sub = cfg.get("text_config")
        if isinstance(sub, dict):
            sub.pop("quantization_config", None)

    edit_config(out_path, _mutate)
