"""Generic FFN-to-MoE upcycling for ASR/TTS checkpoints.

The output uses a portable layout:

    <ffn_prefix>.moe.gate.weight                 [num_experts, hidden]
    <ffn_prefix>.moe.experts.{e}.<proj>.weight   original FFN projections

Stock Transformers speech classes do not read this layout. The assembler writes
`polymerge_speech_moe.json` describing the blocks; a MoE-aware modeling file is
required at inference. Text-backbone speech models can instead use the regular
`--moe` command with a supported target format.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from polymerge.io.metadata import copy_model_metadata, edit_config
from polymerge.io.safetensors_io import SafetensorsReader, SafetensorsWriter, resolve_model_path
from polymerge.speech import component_of
from polymerge.ui.console import console, create_merge_progress
from polymerge.utils import human_bytes

PROJECTION_SETS: Tuple[Tuple[str, ...], ...] = (
    ("gate_proj", "up_proj", "down_proj"),
    ("w1", "w3", "w2"),
    ("fc1", "fc2"),
    ("linear1", "linear2"),
)
_PROJ_RE = re.compile(
    r"^(?P<prefix>.*)\.(?P<proj>gate_proj|up_proj|down_proj|w1|w2|w3|fc1|fc2|linear1|linear2)\.weight$"
)


@dataclass
class FFNBlock:
    prefix: str
    projections: Tuple[str, ...]
    hidden_size: int


def _pick_projection_set(present: Iterable[str]) -> Optional[Tuple[str, ...]]:
    present = set(present)
    for candidate in PROJECTION_SETS:
        if all(p in present for p in candidate):
            return candidate
    return None


def discover_ffn_blocks(
    reader: SafetensorsReader,
    include: Optional[Sequence[str]] = None,
) -> List[FFNBlock]:
    groups: Dict[str, Dict[str, str]] = {}
    for name in reader.weight_map:
        match = _PROJ_RE.match(name)
        if not match:
            continue
        prefix = match.group("prefix")
        groups.setdefault(prefix, {})[match.group("proj")] = name

    include_set = set(include) if include else None
    blocks: List[FFNBlock] = []
    for prefix, projections in sorted(groups.items()):
        chosen = _pick_projection_set(projections.keys())
        if chosen is None:
            continue
        if include_set is not None and component_of(prefix) not in include_set:
            continue
        shapes = [tuple(reader.get_tensor(projections[p]).shape) for p in chosen]
        hidden = None
        for proj, shape in zip(chosen, shapes):
            if len(shape) != 2:
                continue
            if proj in ("fc1", "w1", "w3", "gate_proj", "up_proj", "linear1"):
                hidden = shape[-1]
                break
        if hidden is None:
            for proj, shape in zip(chosen, shapes):
                if len(shape) == 2:
                    hidden = shape[0]
                    break
        if hidden is None:
            raise ValueError(f"Cannot infer hidden size for FFN block {prefix!r}")
        blocks.append(FFNBlock(prefix=prefix, projections=chosen, hidden_size=hidden))
    return blocks


class SpeechMoEAssembler:
    def __init__(
        self,
        base_model: str,
        expert_models: Optional[Sequence[str]] = None,
        include: Optional[Sequence[str]] = None,
        num_experts: Optional[int] = None,
        gate_mode: str = "uniform_random",
        top_k: int = 1,
        seed: int = 42,
        chunk_size_bytes: int = 2_000_000_000,
    ):
        if not base_model:
            raise ValueError("Speech MoE assembly requires base_model")
        if gate_mode not in ("uniform_random", "random"):
            raise ValueError(f"Unknown gate_mode {gate_mode!r}")
        self.base_model_path = resolve_model_path(base_model)
        self.expert_paths = [resolve_model_path(p) for p in (expert_models or [])]
        self.include = list(include) if include else None
        self.num_experts = int(num_experts) if num_experts else (len(self.expert_paths) or 4)
        if self.num_experts < 2:
            raise ValueError("Speech MoE needs at least 2 experts")
        if self.expert_paths and len(self.expert_paths) != self.num_experts:
            raise ValueError(
                f"num_experts={self.num_experts} but {len(self.expert_paths)} expert models were provided"
            )
        if not (1 <= int(top_k) <= self.num_experts):
            raise ValueError(f"top_k must be in 1..{self.num_experts}, got {top_k}")
        self.gate_mode = gate_mode
        self.top_k = int(top_k)
        self.seed = int(seed)
        self.chunk_size_bytes = chunk_size_bytes

    def assemble(self, output_dir: str):
        torch.manual_seed(self.seed)
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        inputs = {self.base_model_path.resolve(), *[p.resolve() for p in self.expert_paths]}
        if out_path.resolve() in inputs:
            raise ValueError("Output directory must differ from every input model directory")

        base_reader = SafetensorsReader(self.base_model_path)
        expert_readers = [SafetensorsReader(p) for p in self.expert_paths]
        blocks = discover_ffn_blocks(base_reader, self.include)
        if not blocks:
            base_reader.close()
            for r in expert_readers:
                r.close()
            raise ValueError(
                f"No supported FFN blocks found in {self.base_model_path} for include={self.include}"
            )

        ffn_keys = set()
        for block in blocks:
            for proj in block.projections:
                ffn_keys.add(f"{block.prefix}.{proj}.weight")
                ffn_keys.add(f"{block.prefix}.{proj}.bias")
        writer = SafetensorsWriter(out_path, max_shard_bytes=self.chunk_size_bytes)
        total_bytes = 0

        console.print(
            f"[bold cyan]Speech MoE upcycling: {len(blocks)} blocks, "
            f"{self.num_experts} experts, top-{self.top_k}[/bold cyan]"
        )
        if not self.expert_paths:
            console.print(
                "[yellow]No expert models provided: every expert is a copy of the base FFN "
                "(train afterwards to specialize experts).[/yellow]"
            )
        console.print(
            "[yellow]Note: the generic .moe.* layout needs a MoE-aware modeling class; "
            "stock Transformers speech classes will not read it.[/yellow]"
        )

        with create_merge_progress() as progress:
            task = progress.add_task("[cyan]Writing speech MoE blocks...", total=len(base_reader.weight_map))

            for name in base_reader.weight_map:
                progress.update(task, advance=1, description=f"[cyan]{name[:35]}")
                if name in ffn_keys:
                    continue
                t = base_reader.get_tensor(name)
                if t is not None:
                    writer.add_tensor(name, t)
                    total_bytes += t.numel() * t.element_size()

            for block in blocks:
                scale = (1.0 / block.hidden_size) ** 0.5
                if self.gate_mode == "uniform_random":
                    gate = (torch.rand(self.num_experts, block.hidden_size) * 2 * scale - scale)
                else:
                    gate = torch.randn(self.num_experts, block.hidden_size) * 0.02
                gate = gate.to(torch.bfloat16)
                writer.add_tensor(f"{block.prefix}.moe.gate.weight", gate)
                total_bytes += gate.numel() * gate.element_size()

                for expert_idx in range(self.num_experts):
                    source = expert_readers[expert_idx] if expert_readers else base_reader
                    for proj in block.projections:
                        src_name = f"{block.prefix}.{proj}.weight"
                        tensor = source.get_tensor(src_name)
                        if tensor is None:
                            raise ValueError(
                                f"Expert model {source.model_dir} is missing {src_name!r}"
                            )
                        dst = f"{block.prefix}.moe.experts.{expert_idx}.{proj}.weight"
                        writer.add_tensor(dst, tensor)
                        total_bytes += tensor.numel() * tensor.element_size()
                        bias_name = f"{block.prefix}.{proj}.bias"
                        bias = source.get_tensor(bias_name)
                        if bias is not None:
                            dst_bias = f"{block.prefix}.moe.experts.{expert_idx}.{proj}.bias"
                            writer.add_tensor(dst_bias, bias)
                            total_bytes += bias.numel() * bias.element_size()

        writer.finalize(total_size=total_bytes)
        copy_model_metadata(self.base_model_path, out_path, overwrite_config=True)

        def _mutate(cfg: dict):
            cfg["num_local_experts"] = self.num_experts
            cfg["num_experts_per_tok"] = self.top_k
            cfg["moe_top_k"] = self.top_k
            cfg["polymerge_speech_moe"] = {
                "layout": "generic",
                "blocks": [block.prefix for block in blocks],
                "projections": {block.prefix: list(block.projections) for block in blocks},
                "num_experts": self.num_experts,
                "top_k": self.top_k,
                "requires_custom_modeling": True,
            }

        edit_config(out_path, _mutate)
        manifest = {
            "format": "polymerge-speech-moe",
            "layout": "generic",
            "base_model": str(self.base_model_path),
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "gate_mode": self.gate_mode,
            "blocks": [
                {"prefix": b.prefix, "projections": list(b.projections), "hidden_size": b.hidden_size}
                for b in blocks
            ],
            "requires_custom_modeling": True,
        }
        (out_path / "polymerge_speech_moe.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )

        base_reader.close()
        for r in expert_readers:
            r.close()
        console.print(
            f"[bold green]✓ Speech MoE written to {out_path} ({human_bytes(total_bytes)})[/bold green]"
        )
        return manifest
