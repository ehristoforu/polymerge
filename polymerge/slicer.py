import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from polymerge.io.metadata import copy_model_metadata, edit_config
from polymerge.io.safetensors_io import SafetensorsReader, SafetensorsWriter, resolve_model_path
from polymerge.utils import human_bytes, free_memory
from polymerge.ui.console import console, create_merge_progress

LAYER_PREFIXES = ("model.layers.", "model.language_model.layers.")


def _layer_pattern(prefix: str):
    return re.compile(r"^" + re.escape(prefix) + r"(\d+)\.")


def _detect_layer_prefix(reader: SafetensorsReader) -> Optional[str]:
    for candidate in LAYER_PREFIXES:
        if any(k.startswith(candidate) for k in reader.weight_map):
            return candidate
    return None


class LayerSlicer:
    def __init__(self, slices: List[Dict[str, Any]], chunk_size_bytes: int = 2_000_000_000):
        self.slices = slices
        self.chunk_size_bytes = chunk_size_bytes

    def execute(self, output_dir: str):
        if not self.slices:
            raise ValueError("Layer slicing requires at least one slice with `sources`")

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        model_readers: Dict[str, SafetensorsReader] = {}
        for s in self.slices:
            for src in s.get("sources", []):
                m_path = src.get("model")
                if m_path and m_path not in model_readers:
                    resolved = resolve_model_path(m_path)
                    if out_path.resolve() == resolved.resolve():
                        raise ValueError("Output directory must differ from every source model")
                    model_readers[m_path] = SafetensorsReader(resolved)
        if not model_readers:
            raise ValueError("Layer slicing config has no `sources` with a `model`")

        first_model_reader = list(model_readers.values())[0]
        out_prefix = _detect_layer_prefix(first_model_reader)
        if out_prefix is None:
            raise NotImplementedError(
                "Layer slicing supports `model.layers.*` and `model.language_model.layers.*` only."
            )
        first_pattern = _layer_pattern(out_prefix)
        first_indices = {
            int(m.group(1))
            for k in first_model_reader.weight_map
            if (m := first_pattern.match(k))
        }
        total_layers = len(first_indices)
        if total_layers == 0:
            raise ValueError(f"No transformer layers found in {first_model_reader.model_dir}")

        console.print(f"[bold cyan]Executing Layer Slicing & Stacking into {len(self.slices)} slices...[/bold cyan]")
        writer = SafetensorsWriter(out_path, max_shard_bytes=self.chunk_size_bytes)
        total_bytes = 0

        # Copy non-layer weights from the primary model (embeddings, lm_head, MTP, ...).
        for name in first_model_reader.weight_map.keys():
            if first_pattern.match(name):
                continue
            t = first_model_reader.get_tensor(name)
            if t is not None:
                writer.add_tensor(name, t)
                total_bytes += t.numel() * t.element_size()

        expected_shapes: Dict[str, Tuple[int, ...]] = {}
        picked_source_layers: List[int] = []
        target_layer_idx = 0
        with create_merge_progress() as progress:
            task = progress.add_task("[cyan]Slicing layers...", total=len(self.slices))

            for s_idx, s in enumerate(self.slices):
                progress.update(task, advance=1, description=f"[cyan]Slice {s_idx + 1}")
                for src in s.get("sources", []):
                    m_name = src.get("model")
                    if m_name not in model_readers:
                        raise ValueError(f"Slice {s_idx + 1} references unknown model {m_name!r}")
                    reader = model_readers[m_name]
                    reader_prefix = _detect_layer_prefix(reader)
                    if reader_prefix is None:
                        raise NotImplementedError(f"Model {m_name!r} has no supported transformer layers")
                    pattern = _layer_pattern(reader_prefix)
                    available = sorted(
                        int(m.group(1)) for k in reader.weight_map if (m := pattern.match(k))
                    )
                    l_start, l_end = src.get("layer_range", [0, 0])
                    l_start, l_end = int(l_start), int(l_end)
                    if l_start < 0 or l_end <= l_start:
                        raise ValueError(f"Slice {s_idx + 1}: invalid layer_range {src.get('layer_range')}")
                    if l_start < available[0] or l_end > available[-1] + 1:
                        raise ValueError(
                            f"Slice {s_idx + 1}: layer_range {src.get('layer_range')} outside "
                            f"available layers {available[0]}..{available[-1]}"
                        )

                    for source_l in range(l_start, l_end):
                        prefix = f"{reader_prefix}{source_l}."
                        matching = [k for k in reader.weight_map.keys() if k.startswith(prefix)]
                        if not matching:
                            raise ValueError(
                                f"Slice {s_idx + 1}: layer {source_l} not found under {reader_prefix!r}"
                            )
                        for k in matching:
                            sub_name = k[len(prefix):]
                            new_name = f"{out_prefix}{target_layer_idx}.{sub_name}"
                            t = reader.get_tensor(k)
                            if t is None:
                                continue
                            shape = tuple(t.shape)
                            expected = expected_shapes.setdefault(sub_name, shape)
                            if shape != expected:
                                raise ValueError(
                                    f"Slice {s_idx + 1}: tensor {sub_name!r} has shape {shape}, "
                                    f"expected {expected} from earlier slices. "
                                    "Slicing models with different hidden/intermediate sizes is not supported."
                                )
                            writer.add_tensor(new_name, t)
                            total_bytes += t.numel() * t.element_size()

                        picked_source_layers.append(source_l)
                        target_layer_idx += 1
                        free_memory()

        if target_layer_idx == 0:
            raise ValueError("Layer slicing produced no layers; check `layer_range` values")

        writer.finalize(total_size=total_bytes)
        copy_model_metadata(first_model_reader.model_dir, out_path, overwrite_config=True)

        old_to_new = {old: new for new, old in enumerate(picked_source_layers)}

        def _remap_lists(cfg: dict):
            layer_types = cfg.get("layer_types")
            if (
                isinstance(layer_types, list)
                and len(layer_types) >= total_layers
                and all(i < len(layer_types) for i in picked_source_layers)
            ):
                cfg["layer_types"] = [layer_types[i] for i in picked_source_layers]
            mlp_only = cfg.get("mlp_only_layers")
            if isinstance(mlp_only, list):
                cfg["mlp_only_layers"] = [old_to_new[i] for i in mlp_only if i in old_to_new]
            if "first_k_dense_replace" in cfg:
                cfg["first_k_dense_replace"] = min(int(cfg["first_k_dense_replace"]), target_layer_idx)

        def _mutate(cfg: dict):
            cfg["num_hidden_layers"] = target_layer_idx
            _remap_lists(cfg)
            sub = cfg.get("text_config")
            if isinstance(sub, dict):
                sub["num_hidden_layers"] = target_layer_idx
                _remap_lists(sub)

        edit_config(out_path, _mutate)

        for r in model_readers.values():
            r.close()
        console.print(f"[bold green]✓ Layer Slicing Completed! Target layers: {target_layer_idx} ({human_bytes(total_bytes)})[/bold green]")
