import json
import shutil
import zlib
from pathlib import Path
from typing import List, Optional

import torch
import yaml

from polymerge.config import MergeConfig
from polymerge.filter import TensorFilter
from polymerge.io.metadata import (
    QWEN35_TEXT_PREFIX,
    copy_model_metadata,
    is_qwen35_multimodal,
    sanitize_vision_config,
    strip_quantization_config,
)
from polymerge.io.safetensors_io import resolve_model_path, SafetensorsReader, SafetensorsWriter
from polymerge.methods import get_merge_method
from polymerge.speech import component_of, detect_speech_profile, speech_component_weights, validate_speech_models
from polymerge.ui.console import console, print_banner, print_plan_table, create_merge_progress
from polymerge.utils import select_device, free_memory, human_bytes

class MergeEngine:
    def __init__(self, config: MergeConfig):
        self.config = config
        self.device = select_device(config.device)
        self.tensor_filter = TensorFilter(
            ignore_vision=config.ignore_vision,
            custom_ignore_patterns=config.ignore_patterns,
            skip_patterns=config.skip_patterns,
        )
        self.merge_method = get_merge_method(config.merge_method)
        # FP8 block-quantization block size (rows, cols); overridden from config.json.
        self._fp8_block = (128, 128)
        self._fp8_merged = False
        self._qwen35_text_only = False
        self._speech_profile = "off"
        self._selected_components = set(config.speech_components)
        self._component_weights = dict(config.component_weights)

    def run(self, output_dir: str):
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        if self.config.staged:
            self._run_staged(out_path)
        else:
            self._run_direct(out_path)

    def _run_staged(self, final_output_dir: Path):
        stages = self.config.stages
        if not stages:
            raise ValueError("staged=true but no stages were provided")
        # Intermediate stages live next to the output, never inside it, so a
        # later `--push-to-hub` cannot upload them by accident.
        stages_dir = final_output_dir.parent / f"{final_output_dir.name}_stages"
        stages_dir.mkdir(parents=True, exist_ok=True)
        console.print(f"[bold yellow]Executing {len(stages)} Stages Workflow...[/bold yellow]")
        prev_output = None
        for i, stage_dict in enumerate(stages, start=1):
            console.print(f"\n[bold magenta]=== Stage {i}/{len(stages)}: {stage_dict.get('name', f'Stage {i}')} ===[/bold magenta]")
            stage_out = final_output_dir if i == len(stages) else stages_dir / f"stage_{i}"
            stage_out.mkdir(parents=True, exist_ok=True)

            stage_cfg_data = dict(stage_dict)
            if prev_output and stage_cfg_data.get("use_previous_output_as_base", False):
                stage_cfg_data["base_model"] = str(prev_output)

            models_raw = stage_cfg_data.get("models", [])
            for m in models_raw:
                if isinstance(m, dict) and m.get("model") == "PREVIOUS_STAGE":
                    m["model"] = str(prev_output)

            stage_cfg = MergeConfig.from_yaml(yaml.dump(stage_cfg_data))
            # Inherit run-wide flags that the stage YAML does not repeat.
            stage_cfg.device = self.config.device
            stage_cfg.chunk_size_bytes = self.config.chunk_size_bytes
            stage_cfg.num_threads = self.config.num_threads
            stage_cfg.out_format = self.config.out_format
            stage_cfg.seed = stage_cfg_data.get("seed", self.config.seed)
            if "ignore_patterns" not in stage_cfg_data:
                stage_cfg.ignore_patterns = self.config.ignore_patterns
            if "ignore_vision" not in stage_cfg_data:
                stage_cfg.ignore_vision = self.config.ignore_vision
            if "dtype" not in stage_cfg_data:
                stage_cfg.dtype = self.config.dtype
            if "speech_profile" not in stage_cfg_data:
                stage_cfg.speech_profile = self.config.speech_profile
            if "speech_components" not in stage_cfg_data:
                stage_cfg.speech_components = self.config.speech_components
            if "component_weights" not in stage_cfg_data:
                stage_cfg.component_weights = self.config.component_weights

            sub_engine = MergeEngine(stage_cfg)
            sub_engine._run_direct(stage_out)
            prev_output = stage_out
            free_memory()

        shutil.rmtree(stages_dir, ignore_errors=True)

    @staticmethod
    def _is_fp8(t) -> bool:
        return str(getattr(t, "dtype", "")).startswith("torch.float8")

    def _dequant_fp8(self, w, scale):
        """Dequantize an FP8 tensor with scalar, per-row/column or block inverse scale."""
        import math

        import torch
        wf = w.to(torch.float32)
        sf = scale.to(torch.float32)
        if sf.numel() == 1:
            return wf * sf.reshape(())
        if wf.dim() != 2:
            raise ValueError(f"Unsupported FP8 weight layout {tuple(wf.shape)}; expected 2D")

        out_f, in_f = wf.shape
        if sf.dim() == 1:
            if sf.numel() != out_f:
                raise ValueError(f"FP8 scale length {sf.numel()} does not match {out_f} output rows")
            return wf * sf.reshape(out_f, 1)
        if sf.dim() != 2:
            raise ValueError(f"Unsupported FP8 scale layout {tuple(sf.shape)}")
        if tuple(sf.shape) == (out_f, in_f):
            return wf * sf
        if tuple(sf.shape) == (out_f, 1):
            return wf * sf
        if tuple(sf.shape) == (1, in_f):
            return wf * sf
        bh, bw = self._fp8_block
        block_h, block_w = math.ceil(out_f / bh), math.ceil(in_f / bw)
        if tuple(sf.shape) == (block_h, block_w):
            se = sf.repeat_interleave(bh, 0).repeat_interleave(bw, 1)[:out_f, :in_f]
            return wf * se
        if tuple(sf.shape) == (block_w, block_h):
            se = sf.T.repeat_interleave(bh, 0).repeat_interleave(bw, 1)[:out_f, :in_f]
            return wf * se
        raise ValueError(
            f"FP8 scale shape {tuple(sf.shape)} does not match weight {tuple(wf.shape)} "
            f"(block {self._fp8_block}); refusing to write silently wrong weights."
        )

    def _read_tensor(self, reader, name: str):
        """Read a tensor, dequantizing FP8 weights via their `_scale_inv` sibling."""
        t = reader.get_tensor(name)
        if t is None:
            return None
        if self._is_fp8(t):
            self._fp8_merged = True
            scale = reader.get_tensor(name + "_scale_inv")
            if scale is None:
                raise ValueError(
                    f"FP8 tensor {name!r} has no {name + '_scale_inv'!r} sibling; "
                    "dequantizing without the inverse scale would produce garbage."
                )
            return self._dequant_fp8(t, scale)
        return t

    def _load_fp8_block(self, model_dir: Path):
        try:
            cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
            qc = cfg.get("quantization_config") or {}
            bs = qc.get("weight_block_size")
            if isinstance(bs, (list, tuple)) and len(bs) == 2:
                self._fp8_block = (int(bs[0]), int(bs[1]))
        except Exception:
            pass

    def _sync_output_dtype(self, out_path: Path):
        from polymerge.io.metadata import edit_config

        def _mutate(cfg: dict):
            cfg["torch_dtype"] = self.config.dtype
            if "dtype" in cfg:
                cfg["dtype"] = self.config.dtype

        edit_config(out_path, _mutate)

    def _output_name(self, name: str) -> str:
        if self._qwen35_text_only and name.startswith(QWEN35_TEXT_PREFIX):
            return "model." + name[len(QWEN35_TEXT_PREFIX):]
        return name

    def _run_direct(self, out_path: Path):
        print_banner()
        print_plan_table(
            merge_method=self.config.merge_method,
            base_model=self.config.base_model,
            models=self.config.models,
            device=str(self.device),
            out_format=self.config.out_format,
        )

        if self.config.seed is not None:
            torch.manual_seed(int(self.config.seed))
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(int(self.config.seed))
        torch.set_num_threads(int(self.config.num_threads))

        base_dir: Optional[Path] = None
        base_reader: Optional[SafetensorsReader] = None
        if self.config.base_model:
            with console.status(f"[bold green]Locating base model: {self.config.base_model}..."):
                base_dir = resolve_model_path(self.config.base_model, revision=self.config.revision)
                base_reader = SafetensorsReader(base_dir)
                self._load_fp8_block(base_dir)

        source_readers: List[SafetensorsReader] = []
        source_dirs: List[Path] = []
        for sm in self.config.models:
            with console.status(f"[bold green]Locating source: {sm.model}..."):
                s_dir = resolve_model_path(sm.model, revision=self.config.revision)
                source_dirs.append(s_dir)
                source_readers.append(SafetensorsReader(s_dir))

        if not base_reader and not source_readers:
            raise ValueError("Nothing to merge: provide a base_model and/or at least one source model")

        all_source_dirs = {d.resolve() for d in source_dirs}
        if base_dir:
            all_source_dirs.add(base_dir.resolve())
        if out_path.resolve() in all_source_dirs:
            raise ValueError("Output directory must differ from every input model directory")

        probe = base_dir or (source_dirs[0] if source_dirs else None)
        if self.config.speech_profile != "off" and probe is not None:
            names = base_reader.weight_map.keys() if base_reader else None
            detected = detect_speech_profile(probe, names)
            self._speech_profile = detected if self.config.speech_profile == "auto" else self.config.speech_profile
            if self._speech_profile != "off":
                console.print(
                    f"[bold cyan]Speech profile: {self._speech_profile.upper()}[/bold cyan]"
                    + (f" | components: {sorted(self._selected_components)}" if self._selected_components else "")
                )
                for warning in validate_speech_models(base_dir or source_dirs[0], source_dirs):
                    console.print(f"[yellow]Speech config warning: {warning}[/yellow]")

        if self.config.ignore_vision:
            if probe is not None and is_qwen35_multimodal(probe):
                self._qwen35_text_only = True
                console.print(
                    "[yellow]Qwen3.5/3.6 VLM detected: stripping vision and converting the "
                    "text tower to a text-only checkpoint (model.language_model.* -> model.*).[/yellow]"
                )

        try:
            all_tensor_names = []
            if base_reader:
                all_tensor_names.extend(base_reader.weight_map.keys())
            for sr in source_readers:
                for k in sr.weight_map.keys():
                    if k not in all_tensor_names:
                        all_tensor_names.append(k)

            all_tensor_names_set = set(all_tensor_names)
            weights = [m.weight for m in self.config.models]
            densities = [m.density for m in self.config.models]
            seed = int(self.config.seed)

            writer = SafetensorsWriter(out_path, max_shard_bytes=self.config.chunk_size_bytes)
            total_processed_bytes = 0
            ignored_count = 0
            merged_count = 0
            copied_count = 0

            with create_merge_progress() as progress:
                task = progress.add_task("[cyan]Merging tensors...", total=len(all_tensor_names))

                for name in all_tensor_names:
                    progress.update(task, advance=1, description=f"[cyan]Tensor: [white]{name[:35]}")

                    if self.tensor_filter.should_ignore(name):
                        ignored_count += 1
                        continue
                    if self._qwen35_text_only and name.startswith("mtp."):
                        ignored_count += 1
                        continue

                    # Drop FP8 inverse-scale sidecars: their weights are dequantized to a
                    # normal dtype during merge, so a leftover scale would be meaningless.
                    if name.endswith("_scale_inv") and name[:-len("_scale_inv")] in all_tensor_names_set:
                        continue

                    base_t = self._read_tensor(base_reader, name) if base_reader else None
                    component = component_of(name) if (self._speech_profile != "off" or self._selected_components) else None
                    if self._selected_components and component not in self._selected_components:
                        kept = base_t
                        if kept is None:
                            for sr in source_readers:
                                kept = self._read_tensor(sr, name)
                                if kept is not None:
                                    break
                        if kept is not None:
                            writer.add_tensor(self._output_name(name), kept)
                            total_processed_bytes += kept.numel() * kept.element_size()
                            copied_count += 1
                        continue

                    if self.tensor_filter.should_skip_merge(name):
                        kept = base_t
                        if kept is None:
                            for sr in source_readers:
                                kept = self._read_tensor(sr, name)
                                if kept is not None:
                                    break
                        if kept is not None:
                            writer.add_tensor(self._output_name(name), kept)
                            total_processed_bytes += kept.numel() * kept.element_size()
                            copied_count += 1
                        continue

                    if base_t is not None and (not base_t.is_floating_point()):
                        writer.add_tensor(self._output_name(name), base_t)
                        total_processed_bytes += base_t.numel() * base_t.element_size()
                        copied_count += 1
                        continue

                    present_sources = []
                    present_weights = []
                    present_densities = []

                    for idx, sr in enumerate(source_readers):
                        t = self._read_tensor(sr, name)
                        if t is not None:
                            if self.device.type != "cpu":
                                t = t.to(self.device)
                            present_sources.append(t)
                            present_weights.append(
                                weights[idx] * speech_component_weights(component, self._component_weights)
                            )
                            present_densities.append(densities[idx])

                    if not present_sources:
                        if base_t is not None:
                            writer.add_tensor(self._output_name(name), base_t)
                            total_processed_bytes += base_t.numel() * base_t.element_size()
                            copied_count += 1
                        continue

                    if base_t is not None and self.device.type != "cpu":
                        base_t_dev = base_t.to(self.device)
                    else:
                        base_t_dev = base_t

                    if present_weights and sum(abs(w) for w in present_weights) < 1e-12:
                        kept = base_t if base_t is not None else present_sources[0]
                        writer.add_tensor(self._output_name(name), kept)
                        total_processed_bytes += kept.numel() * kept.element_size()
                        copied_count += 1
                        continue

                    if len(present_sources) == 1 and base_t is None:
                        merged = present_sources[0]
                    else:
                        merge_params = dict(self.config.parameters)
                        merge_params["seed"] = seed
                        merge_params["tensor_tag"] = zlib.crc32(name.encode("utf-8"))
                        merged = self.merge_method.merge(
                            base_tensor=base_t_dev,
                            source_tensors=present_sources,
                            weights=present_weights,
                            densities=present_densities,
                            parameters=merge_params,
                        )

                    if self.config.dtype == "bfloat16":
                        merged = merged.to(torch.bfloat16)
                    elif self.config.dtype == "float16":
                        merged = merged.to(torch.float16)
                    elif self.config.dtype == "float32":
                        merged = merged.to(torch.float32)

                    if not torch.isfinite(merged).all():
                        raise ValueError(
                            f"Non-finite values produced for tensor {name!r}; "
                            "check density/epsilon/darex_q and weights."
                        )
                    merged_cpu = merged.to("cpu")
                    writer.add_tensor(self._output_name(name), merged_cpu)
                    total_processed_bytes += merged_cpu.numel() * merged_cpu.element_size()
                    merged_count += 1

                    del present_sources, base_t, base_t_dev, merged, merged_cpu

            meta_source = base_dir or (source_dirs[0] if source_dirs else None)
            with console.status("[bold green]Finalizing shards and metadata..."):
                writer.finalize(total_size=total_processed_bytes)
                if meta_source is not None:
                    copy_model_metadata(meta_source, out_path, overwrite_config=True)
                    if self.config.ignore_vision:
                        sanitize_vision_config(out_path)
                    self._sync_output_dtype(out_path)
                    if self._fp8_merged:
                        strip_quantization_config(out_path)
        finally:
            readers = ([base_reader] if base_reader else []) + source_readers
            for r in readers:
                r.close()

        console.print("\n[bold green]✓ Merge Completed Successfully![/bold green]")
        console.print(f"  • Total tensors merged: [bold]{merged_count}[/bold]")
        console.print(f"  • Non-mergeable / base preserved: [bold]{copied_count}[/bold]")
        console.print(f"  • Ignored (vision / custom filters): [bold]{ignored_count}[/bold]")
        console.print(f"  • Total model size: [bold]{human_bytes(total_processed_bytes)}[/bold]")
        console.print(f"  • Output saved to: [cyan]{out_path.absolute()}[/cyan]\n")
