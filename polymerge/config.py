import math
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml

from polymerge.speech import SPEECH_COMPONENTS, SPEECH_PROFILES

SUPPORTED_DTYPES = ("bfloat16", "float16", "float32")
SUPPORTED_OUT_FORMATS = ("safetensors",)
KNOWN_KEYS = {
    "merge_method", "base_model", "models", "parameters", "dtype", "ignore_vision",
    "ignore_patterns", "skip_patterns", "chunk_size_bytes", "device", "num_threads",
    "staged", "stages", "out_format", "seed", "revision",
    # per-stage keys
    "name", "use_previous_output_as_base",
    # non-merge config modes (MoE / slicing) parsed by the same loader
    "slices", "gate_mode", "target_format", "shared_expert",
    "speech_profile", "speech_components", "component_weights",
    # speech-MoE config keys
    "include", "num_experts", "top_k",
}

@dataclass
class SourceModelConfig:
    model: str
    weight: float = 1.0
    density: float = 1.0
    parameters: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not self.model:
            raise ValueError("Model path/id must not be empty")
        if not math.isfinite(self.weight):
            raise ValueError(f"Model {self.model!r}: weight must be finite, got {self.weight}")
        if not (0.0 < self.density <= 1.0):
            raise ValueError(
                f"Model {self.model!r}: density must be in (0, 1], got {self.density}. "
                "A density of 0 or above 1 silently corrupts the merge."
            )

@dataclass
class MergeConfig:
    merge_method: str = "linear"
    base_model: Optional[str] = None
    models: List[SourceModelConfig] = field(default_factory=list)
    parameters: Dict[str, Any] = field(default_factory=dict)
    dtype: str = "bfloat16"
    ignore_vision: bool = True
    ignore_patterns: List[str] = field(default_factory=list)
    skip_patterns: List[str] = field(default_factory=list)
    chunk_size_bytes: int = 2_000_000_000
    device: str = "auto"
    num_threads: int = 4
    staged: bool = False
    stages: List[Dict[str, Any]] = field(default_factory=list)
    out_format: str = "safetensors"
    seed: int = 42
    revision: Optional[str] = None
    speech_profile: str = "auto"
    speech_components: List[str] = field(default_factory=list)
    component_weights: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        if self.dtype not in SUPPORTED_DTYPES:
            raise ValueError(f"Unsupported dtype {self.dtype!r}; choose one of {SUPPORTED_DTYPES}")
        if self.chunk_size_bytes <= 0:
            raise ValueError(f"chunk_size_bytes must be positive, got {self.chunk_size_bytes}")
        if self.seed is None or int(self.seed) < 0:
            raise ValueError(f"seed must be a non-negative integer, got {self.seed!r}")
        if self.out_format not in SUPPORTED_OUT_FORMATS:
            raise ValueError(
                f"Unsupported out_format {self.out_format!r}; only {SUPPORTED_OUT_FORMATS} is implemented"
            )
        if int(self.num_threads) < 1:
            raise ValueError(f"num_threads must be positive, got {self.num_threads}")
        if self.speech_profile not in SPEECH_PROFILES:
            raise ValueError(f"speech_profile must be one of {SPEECH_PROFILES}, got {self.speech_profile!r}")
        unknown_components = set(self.speech_components) - set(SPEECH_COMPONENTS)
        if unknown_components:
            raise ValueError(
                f"Unknown speech_components {sorted(unknown_components)}; "
                f"choose from {SPEECH_COMPONENTS}"
            )
        for name, value in self.component_weights.items():
            if name not in SPEECH_COMPONENTS:
                raise ValueError(f"Unknown component_weights key {name!r}")
            if not math.isfinite(float(value)):
                raise ValueError(f"component_weights[{name!r}] must be finite")

    @classmethod
    def from_yaml(cls, path_or_str: str) -> "MergeConfig":
        data = None
        base_dir = Path.cwd()
        if len(path_or_str) < 260 and not ("\n" in path_or_str):
            p = Path(path_or_str)
            if p.exists() and p.is_file():
                with open(p, "r", encoding="utf-8") as f:
                    data = yaml.safe_load(f)
                base_dir = p.resolve().parent
        if data is None:
            data = yaml.safe_load(path_or_str)
        if data is None:
            data = {}
        if not isinstance(data, dict):
            raise ValueError("Merge config must be a YAML mapping")

        unknown = set(data) - KNOWN_KEYS
        if unknown:
            warnings.warn(f"Unknown merge config keys ignored: {sorted(unknown)}", stacklevel=2)

        def _local(value):
            if not isinstance(value, str) or not value:
                return value
            candidate = base_dir / value
            return str(candidate) if candidate.exists() else value

        def _num(value, field_name, label):
            try:
                return float(value)
            except (TypeError, ValueError):
                raise ValueError(f"Model {label!r}: {field_name} must be numeric, got {value!r}") from None

        for stage in data.get("stages", []) or []:
            if not isinstance(stage, dict):
                continue
            if "base_model" in stage:
                stage["base_model"] = _local(stage["base_model"])
            stage_models = stage.get("models", [])
            for idx, sm in enumerate(stage_models):
                if isinstance(sm, str):
                    stage_models[idx] = _local(sm)
                elif isinstance(sm, dict) and "model" in sm:
                    sm["model"] = _local(sm["model"])

        models_raw = data.get("models", [])
        models = []
        for m in models_raw:
            if isinstance(m, str):
                models.append(SourceModelConfig(model=_local(m)))
            elif isinstance(m, dict):
                params = m.get("parameters", {})
                label = m.get("model", "")
                w = m.get("weight", params.get("weight", 1.0))
                d = m.get("density", params.get("density", 1.0))
                models.append(
                    SourceModelConfig(
                        model=_local(label),
                        weight=_num(w, "weight", label),
                        density=_num(d, "density", label),
                        parameters=params,
                    )
                )

        return cls(
            merge_method=data.get("merge_method", "linear"),
            base_model=_local(data.get("base_model")),
            models=models,
            parameters=data.get("parameters", {}),
            dtype=data.get("dtype", "bfloat16"),
            ignore_vision=data.get("ignore_vision", True),
            ignore_patterns=data.get("ignore_patterns", []),
            skip_patterns=data.get("skip_patterns", []),
            chunk_size_bytes=data.get("chunk_size_bytes", 2_000_000_000),
            device=data.get("device", "auto"),
            num_threads=data.get("num_threads", 4),
            staged=data.get("staged", False),
            stages=data.get("stages", []),
            out_format=data.get("out_format", "safetensors"),
            seed=data.get("seed", 42),
            revision=data.get("revision"),
            speech_profile=data.get("speech_profile", "auto"),
            speech_components=data.get("speech_components", []),
            component_weights=data.get("component_weights", {}),
        )
