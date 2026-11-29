import re
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import json

EXPERT_PATTERNS = [
    re.compile(r"^(.*(?:\.mlp|\.feed_forward|\.block_sparse_moe))\.(gate_proj|up_proj|down_proj)\.weight$"),
    re.compile(r"^(.*(?:\.mlp|\.feed_forward|\.block_sparse_moe))\.(w1|w2|w3)\.weight$"),
    re.compile(r"^(.*(?:\.mlp|\.feed_forward))\.(fc1|fc2|c_fc|c_proj)\.weight$"),
]

def detect_dense_mlp(tensor_name: str) -> Optional[Tuple[str, str]]:
    for pat in EXPERT_PATTERNS:
        m = pat.match(tensor_name)
        if m:
            prefix, proj = m.group(1), m.group(2)
            if proj in ("gate_proj", "w1", "fc1", "c_fc"):
                std_proj = "w1"
            elif proj in ("down_proj", "w2", "fc2", "c_proj"):
                std_proj = "w2"
            else:
                std_proj = "w3"
            return prefix, std_proj
    return None

class MoEAssembler:
    def __init__(
        self,
        base_model: str,
        expert_models: List[str],
        gate_mode: str = "uniform_random",
        target_format: str = "mixtral",
        shared_expert_model: Optional[str] = None,
        chunk_size_bytes: int = 2_000_000_000,
        seed: int = 42,
    ):
        from polymerge.io.safetensors_io import resolve_model_path
        self.base_model_path = resolve_model_path(base_model)
        self.expert_paths = [resolve_model_path(m) for m in expert_models]
        self.gate_mode = gate_mode
        self.target_format = target_format.lower()
        allowed = {"mixtral", "qwen", "deepseek", "gemma", "gigachat4"}
        if self.target_format not in allowed:
            raise ValueError(
                f"Unknown target_format {target_format!r}; choose one of {sorted(allowed)}"
            )
        if gate_mode not in ("uniform_random", "random"):
            raise ValueError(f"Unknown gate_mode {gate_mode!r}; use uniform_random or random")
        base_cfg_path = self.base_model_path / "config.json"
        if base_cfg_path.exists():
            try:
                base_cfg = json.loads(base_cfg_path.read_text(encoding="utf-8"))
            except Exception:
                base_cfg = {}
            base_model_type = str(base_cfg.get("model_type", ""))
            if self.target_format == "qwen" and base_model_type.startswith(("qwen3_5", "qwen3_6")):
                raise NotImplementedError(
                    "Qwen3.5/3.6 use fused expert tensors (experts.gate_up_proj / down_proj); "
                    "upcycling to the Qwen2 per-expert layout would produce an unloadable model."
                )
            if self.target_format == "gemma":
                raise NotImplementedError(
                    "Gemma MoE output config template is not implemented; refusing to write "
                    "MoE tensors under a dense Gemma architecture."
                )
        if shared_expert_model and self.target_format not in ("qwen", "deepseek", "gigachat4"):
            raise ValueError(
                f"target_format {self.target_format!r} has no shared-expert block; "
                "remove shared_expert or use qwen/deepseek/gigachat4."
            )
        self.shared_expert_path = resolve_model_path(shared_expert_model) if shared_expert_model else None
        self.chunk_size_bytes = chunk_size_bytes
        self.seed = int(seed)

    def assemble(self, output_dir: str):
        import torch
        from polymerge.io.safetensors_io import SafetensorsReader, SafetensorsWriter
        from polymerge.utils import human_bytes, free_memory
        from polymerge.ui.console import console, create_merge_progress

        torch.manual_seed(self.seed)
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        if out_path.resolve() in {self.base_model_path.resolve(), *[p.resolve() for p in self.expert_paths]}:
            raise ValueError("Output directory must differ from every input model directory")

        if not self.expert_paths:
            raise ValueError("MoE assembly requires at least one expert model in 'models'.")
        base_reader = SafetensorsReader(self.base_model_path)
        expert_readers = [SafetensorsReader(p) for p in self.expert_paths]
        shared_reader = SafetensorsReader(self.shared_expert_path) if self.shared_expert_path else None
        writer = SafetensorsWriter(out_path, max_shard_bytes=self.chunk_size_bytes)

        console.print(f"[bold cyan]Assembling MoE from {len(expert_readers)} experts...[/bold cyan]")
        console.print(f"  • Base model: [white]{self.base_model_path}[/white]")
        console.print(f"  • Target format: [green]{self.target_format}[/green]")
        if self.shared_expert_path:
            console.print(f"  • Shared expert: [yellow]{self.shared_expert_path}[/yellow]")

        base_tensors = list(base_reader.weight_map.keys())
        processed_mlp_prefixes = set()
        shared_expert_shapes: Dict[str, Tuple[int, ...]] = {}
        total_bytes = 0

        # Pre-scan for MTP (Multi-Token Prediction / nextn) and MLP-only layers:
        # Any layer that contains `.nextn.` or layers >= num_hidden_layers are MTP speculative layers.
        # In llama.cpp and Qwen official spec, MTP layers are always DENSE, never MoE.
        mtp_layer_indices = set()
        for tname in base_tensors:
            m_nextn = re.search(r"model\.layers\.(\d+)\.nextn\.", tname)
            if m_nextn:
                mtp_layer_indices.add(int(m_nextn.group(1)))

        cfg_path = self.base_model_path / "config.json"
        if cfg_path.exists():
            try:
                with open(cfg_path, "r", encoding="utf-8") as f:
                    b_cfg = json.load(f)
                sub_t = b_cfg.get("text_config", b_cfg)
                num_main_layers = sub_t.get("num_hidden_layers")
                if num_main_layers is not None:
                    # Layers at or above num_hidden_layers are MTP blocks
                    for tname in base_tensors:
                        m_l = re.search(r"model\.layers\.(\d+)\.", tname)
                        if m_l and int(m_l.group(1)) >= num_main_layers:
                            mtp_layer_indices.add(int(m_l.group(1)))
                for mlp_only_l in sub_t.get("mlp_only_layers", []):
                    mtp_layer_indices.add(int(mlp_only_l))
            except Exception:
                pass

        with create_merge_progress() as progress:
            task = progress.add_task("[cyan]Processing base & routing...", total=len(base_tensors))

            for name in base_tensors:
                progress.update(task, advance=1, description=f"[cyan]{name[:35]}")
                
                # Never convert vision/multimodal encoder MLPs into MoE experts
                is_vision_tensor = any(v in name.lower() for v in ("visual.", "vision_tower.", "vision_model.", "mm_projector.", "multi_modal_projector.", "clip.", "vit."))
                
                # Check if this tensor belongs to an MTP layer or has .nextn.
                is_mtp_layer = False
                m_layer = re.search(r"model\.layers\.(\d+)\.", name)
                if m_layer and int(m_layer.group(1)) in mtp_layer_indices:
                    is_mtp_layer = True
                if ".nextn." in name:
                    is_mtp_layer = True

                mlp_info = None if (is_vision_tensor or is_mtp_layer) else detect_dense_mlp(name)

                if mlp_info is None:
                    t = base_reader.get_tensor(name)
                    if t is not None:
                        writer.add_tensor(name, t)
                        total_bytes += t.numel() * t.element_size()
                    continue

                prefix, _ = mlp_info
                if prefix in processed_mlp_prefixes:
                    continue
                processed_mlp_prefixes.add(prefix)

                # Mixtral stores its block under `.block_sparse_moe`, not `.mlp`.
                out_prefix = prefix
                if self.target_format == "mixtral" and prefix.endswith(".mlp"):
                    out_prefix = prefix[:-len(".mlp")] + ".block_sparse_moe"

                num_experts = len(expert_readers)
                # Router dimension must be hidden_size (the input dimension of gate_proj/up_proj)
                sample_t = base_reader.get_tensor(name)
                if sample_t is not None:
                    # In PyTorch linear weights are [out_features, in_features]
                    # For gate_proj / up_proj: in_features is hidden_size (last dimension)
                    # For down_proj: in_features is intermediate_size (last dimension), out_features is hidden_size (shape[0])
                    if "down_proj" in name or "w2" in name or "fc2" in name or "c_proj" in name:
                        hidden_size = sample_t.shape[0]
                    else:
                        hidden_size = sample_t.shape[-1]
                else:
                    hidden_size = 4096

                if self.target_format == "gemma":
                    gate_proj_name = f"{out_prefix}.router.proj.weight"
                    scale_name = f"{out_prefix}.router.scale"
                    per_exp_name = f"{out_prefix}.router.per_expert_scale"

                    if self.gate_mode == "uniform_random":
                        scale_val = (1.0 / hidden_size) ** 0.5
                        gate_weight = (torch.rand(num_experts, hidden_size, dtype=torch.float32) * 2 * scale_val - scale_val).to(torch.bfloat16)
                    else:
                        gate_weight = torch.randn(num_experts, hidden_size, dtype=torch.bfloat16) * 0.02

                    writer.add_tensor(gate_proj_name, gate_weight)
                    total_bytes += gate_weight.numel() * gate_weight.element_size()

                    r_scale = torch.ones(hidden_size, dtype=torch.bfloat16)
                    writer.add_tensor(scale_name, r_scale)
                    total_bytes += r_scale.numel() * r_scale.element_size()

                    per_exp_scale = torch.ones(num_experts, dtype=torch.bfloat16)
                    writer.add_tensor(per_exp_name, per_exp_scale)
                    total_bytes += per_exp_scale.numel() * per_exp_scale.element_size()
                else:
                    gate_name = f"{out_prefix}.gate.weight"
                    if self.gate_mode == "uniform_random":
                        scale_val = (1.0 / hidden_size) ** 0.5
                        gate_weight = (torch.rand(num_experts, hidden_size, dtype=torch.float32) * 2 * scale_val - scale_val).to(torch.bfloat16)
                    else:
                        gate_weight = torch.randn(num_experts, hidden_size, dtype=torch.bfloat16) * 0.02

                    writer.add_tensor(gate_name, gate_weight)
                    total_bytes += gate_weight.numel() * gate_weight.element_size()

                    # GigaChat4 exports a per-expert routing bias alongside the gate
                    if self.target_format == "gigachat4":
                        bias_name = f"{out_prefix}.gate.e_score_correction_bias"
                        bias = torch.zeros(num_experts, dtype=torch.bfloat16)
                        writer.add_tensor(bias_name, bias)
                        total_bytes += bias.numel() * bias.element_size()

                if self.target_format in ("qwen", "deepseek", "gigachat4"):
                    s_source = shared_reader or base_reader
                    shared_prefix = "shared_experts" if self.target_format == "gigachat4" else "shared_expert"
                    for proj_orig, proj_std in [("gate_proj", "w1"), ("down_proj", "w2"), ("up_proj", "w3")]:
                        src_name = f"{prefix}.{proj_orig}.weight"
                        if src_name not in s_source.weight_map:
                            src_name = f"{prefix}.{proj_std}.weight"
                        st = s_source.get_tensor(src_name)
                        if st is None:
                            raise ValueError(
                                f"Shared expert source {s_source.model_dir} is missing "
                                f"required tensor '{src_name}'."
                            )
                        if st is not None:
                            shared_name = f"{out_prefix}.{shared_prefix}.{proj_orig}.weight"
                            writer.add_tensor(shared_name, st)
                            total_bytes += st.numel() * st.element_size()

                for exp_idx, exp_reader in enumerate(expert_readers):
                    for proj_orig, proj_std in [("gate_proj", "w1"), ("down_proj", "w2"), ("up_proj", "w3")]:
                        src_name = f"{prefix}.{proj_orig}.weight"
                        if src_name not in exp_reader.weight_map:
                            src_name = f"{prefix}.{proj_std}.weight"

                        exp_t = exp_reader.get_tensor(src_name)
                        if exp_t is None:
                            raise ValueError(
                                f"Expert model '{self.expert_paths[exp_idx]}' is missing required "
                                f"tensor '{src_name}'. All experts must share the base model's MLP layout."
                            )

                        ref_shape = shared_expert_shapes.setdefault(src_name, tuple(exp_t.shape))
                        if tuple(exp_t.shape) != ref_shape:
                            raise ValueError(
                                f"Expert '{self.expert_paths[exp_idx]}' tensor '{src_name}' has shape "
                                f"{tuple(exp_t.shape)}, expected {ref_shape} (must match other experts)."
                            )

                        if self.target_format == "mixtral":
                            out_name = f"{out_prefix}.experts.{exp_idx}.{proj_std}.weight"
                        else:
                            out_name = f"{out_prefix}.experts.{exp_idx}.{proj_orig}.weight"
                        writer.add_tensor(out_name, exp_t)
                        total_bytes += exp_t.numel() * exp_t.element_size()

                free_memory()

        writer.finalize(total_size=total_bytes)
        self._update_moe_config(out_path, len(expert_readers))
        base_reader.close()
        if shared_reader is not None:
            shared_reader.close()
        for er in expert_readers:
            er.close()
        console.print(f"[bold green]✓ Universal MoE Assembled ({human_bytes(total_bytes)})[/bold green]")

    def _update_moe_config(self, out_path: Path, num_experts: int):
        cfg_path = self.base_model_path / "config.json"
        if cfg_path.exists():
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)

            is_vl = "vision_config" in cfg or "qwen3_vl" in cfg.get("model_type", "") or "qwen3_5" in str(cfg.get("model_type", "")) or "image_token_id" in cfg
            sub_text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else None

            if self.target_format == "mixtral":
                cfg["model_type"] = "mixtral"
                cfg["architectures"] = ["MixtralForCausalLM"]
                cfg["num_local_experts"] = num_experts
                cfg["num_experts_per_tok"] = min(2, num_experts)
                if sub_text_cfg:
                    sub_text_cfg["num_local_experts"] = num_experts
                    sub_text_cfg["num_experts_per_tok"] = min(2, num_experts)
            elif self.target_format == "qwen":
                if is_vl:
                    # Native Qwen3.5/Qwen3.6 MoE Vision-Language
                    cfg["model_type"] = "qwen3_5_moe"
                    cfg["architectures"] = ["Qwen3_5MoeForConditionalGeneration"]
                    if sub_text_cfg:
                        sub_text_cfg["model_type"] = "qwen3_5_moe_text"
                else:
                    cfg["model_type"] = "qwen2_moe"
                    cfg["architectures"] = ["Qwen2MoeForCausalLM"]

                active_experts = min(8, num_experts)
                cfg["num_experts"] = num_experts
                cfg["num_experts_per_tok"] = active_experts

                # Ensure shared expert configuration exists
                cfg["shared_expert_intermediate_size"] = cfg.get("intermediate_size", 0)

                if sub_text_cfg:
                    sub_text_cfg["num_experts"] = num_experts
                    sub_text_cfg["num_experts_per_tok"] = active_experts
                    # Update expert intermediate dimension if dense
                    if "intermediate_size" in sub_text_cfg and "moe_intermediate_size" not in sub_text_cfg:
                        sub_text_cfg["moe_intermediate_size"] = sub_text_cfg["intermediate_size"]
                    if "intermediate_size" in sub_text_cfg and "shared_expert_intermediate_size" not in sub_text_cfg:
                        sub_text_cfg["shared_expert_intermediate_size"] = sub_text_cfg["intermediate_size"]
            elif self.target_format == "deepseek":
                cfg["model_type"] = "deepseek_v2"
                cfg["architectures"] = ["DeepseekV2ForCausalLM"]
                cfg["n_routed_experts"] = num_experts
                cfg["num_experts_per_tok"] = min(6, num_experts)
                if sub_text_cfg:
                    sub_text_cfg["n_routed_experts"] = num_experts
                    sub_text_cfg["num_experts_per_tok"] = min(6, num_experts)
            elif self.target_format == "gigachat4":
                # GigaChat4 MoE: routed experts (top-8) + one always-on shared expert.
                # Attention / linear-attention tensors are inherited from the base model.
                cfg["model_type"] = "gigachat4"
                cfg["architectures"] = ["GigaChat4ForCausalLM"]
                cfg["n_routed_experts"] = num_experts
                cfg["num_experts_per_tok"] = min(8, num_experts)
                cfg.setdefault("n_shared_experts", 1)
                # Every layer is upcycled to MoE, so no leading dense layers remain.
                cfg["first_k_dense_replace"] = 0
                if "moe_intermediate_size" not in cfg and "intermediate_size" in cfg:
                    cfg["moe_intermediate_size"] = cfg["intermediate_size"]
                if sub_text_cfg:
                    sub_text_cfg["n_routed_experts"] = num_experts
                    sub_text_cfg["num_experts_per_tok"] = min(8, num_experts)
                    sub_text_cfg.setdefault("n_shared_experts", cfg.get("n_shared_experts", 1))
                    if "moe_intermediate_size" not in sub_text_cfg and "intermediate_size" in sub_text_cfg:
                        sub_text_cfg["moe_intermediate_size"] = sub_text_cfg["intermediate_size"]
            elif self.target_format == "gemma":
                cfg["num_local_experts"] = num_experts
                cfg["num_experts_per_tok"] = min(8, num_experts)
                if sub_text_cfg:
                    sub_text_cfg["num_local_experts"] = num_experts
                    sub_text_cfg["num_experts_per_tok"] = min(8, num_experts)
            else:
                cfg["num_local_experts"] = num_experts
                cfg["num_experts_per_tok"] = min(2, num_experts)
                if sub_text_cfg:
                    sub_text_cfg["num_local_experts"] = num_experts
                    sub_text_cfg["num_experts_per_tok"] = min(2, num_experts)

            with open(out_path / "config.json", "w", encoding="utf-8") as f:
                json.dump(cfg, f, indent=2)

        from polymerge.io.metadata import copy_model_metadata
        copy_model_metadata(self.base_model_path, out_path, include_config=False)
