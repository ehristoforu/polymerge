from pathlib import Path
from typing import List, Optional

from polymerge.io.metadata import copy_model_metadata
from polymerge.io.safetensors_io import SafetensorsReader, SafetensorsWriter, resolve_model_path
from polymerge.utils import human_bytes
from polymerge.ui.console import console, create_merge_progress

VOCAB_TENSOR_NAMES = [
    "model.embed_tokens.weight",
    "lm_head.weight",
    "transformer.wte.weight",
    "word_embeddings.weight",
]

# Suffix match so nested VLM paths (`model.language_model.embed_tokens.weight`)
# are resized too, not just the exact names above.
VOCAB_TENSOR_SUFFIXES = (
    ".embed_tokens.weight",
    "lm_head.weight",
    ".wte.weight",
    ".word_embeddings.weight",
)


def is_vocab_tensor(name: str) -> bool:
    return any(name.endswith(suffix) for suffix in VOCAB_TENSOR_SUFFIXES)


class TokenizerTool:
    @staticmethod
    def align_vocabularies(
        base_model: str,
        source_models: List[str],
        output_dir: str,
        pad_to_multiple_of: Optional[int] = 64,
    ):
        import torch

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        base_path = resolve_model_path(base_model)
        source_paths = [resolve_model_path(p) for p in source_models]

        if out_path.resolve() in {base_path.resolve(), *[p.resolve() for p in source_paths]}:
            raise ValueError("Output directory must differ from every input model directory")
        base_reader = SafetensorsReader(base_path)
        source_readers = [SafetensorsReader(p) for p in source_paths]

        console.print(f"[bold cyan]Aligning vocabularies across {len(source_models) + 1} models...[/bold cyan]")

        # Find vocabulary sizes from embed_tokens or lm_head
        vocab_sizes = []
        for r in [base_reader] + source_readers:
            sz = None
            for name in r.weight_map:
                if is_vocab_tensor(name):
                    t = r.get_tensor(name)
                    if t is not None:
                        sz = t.shape[0]
                        break
            vocab_sizes.append(sz or 32000)

        target_vocab_size = max(vocab_sizes)
        if pad_to_multiple_of and target_vocab_size % pad_to_multiple_of != 0:
            target_vocab_size = ((target_vocab_size // pad_to_multiple_of) + 1) * pad_to_multiple_of

        console.print(f"  • Base vocab: [yellow]{vocab_sizes[0]}[/yellow]")
        console.print(f"  • Source vocabs: [yellow]{vocab_sizes[1:]}[/yellow]")
        console.print(f"  • Target aligned vocab: [bold green]{target_vocab_size}[/bold green]")
        if target_vocab_size > vocab_sizes[0]:
            console.print(
                "[yellow]Note: tokenizer assets are copied from the base model; rows above "
                "the base vocabulary stay zero unless a wider source provides them.[/yellow]"
            )

        writer = SafetensorsWriter(out_path)
        total_bytes = 0

        with create_merge_progress() as progress:
            task = progress.add_task("[cyan]Resizing & padding embedding layers...", total=len(base_reader.weight_map))

            for key in base_reader.weight_map.keys():
                progress.update(task, advance=1, description=f"[cyan]{key[:35]}")
                t = base_reader.get_tensor(key)
                if t is None:
                    continue

                if is_vocab_tensor(key) and t.shape[0] < target_vocab_size:
                    pad_rows = target_vocab_size - t.shape[0]
                    padding = torch.zeros((pad_rows, *t.shape[1:]), dtype=t.dtype, device=t.device)
                    # Reuse rows that a wider source already has for these token ids.
                    for sr in source_readers:
                        src_t = sr.get_tensor(key)
                        if src_t is not None and src_t.shape[0] > t.shape[0]:
                            take = min(src_t.shape[0], target_vocab_size) - t.shape[0]
                            if take > 0:
                                padding[:take] = src_t[t.shape[0]:t.shape[0] + take].to(t.dtype)
                            break
                    t_aligned = torch.cat([t, padding], dim=0)
                    writer.add_tensor(key, t_aligned)
                    total_bytes += t_aligned.numel() * t_aligned.element_size()
                else:
                    writer.add_tensor(key, t)
                    total_bytes += t.numel() * t.element_size()

        writer.finalize(total_size=total_bytes)
        copy_model_metadata(base_path, out_path, overwrite_config=True)

        # Update config.json vocab_size (root and text_config)
        from polymerge.io.metadata import edit_config

        def _mutate(cfg: dict):
            cfg["vocab_size"] = target_vocab_size
            sub = cfg.get("text_config")
            if isinstance(sub, dict):
                sub["vocab_size"] = target_vocab_size

        edit_config(out_path, _mutate)

        base_reader.close()
        for sr in source_readers:
            sr.close()
        console.print(f"[bold green]✓ Vocabulary alignment complete! ({human_bytes(total_bytes)})[/bold green]")

    @staticmethod
    def truncate_vocab(
        model_path: str,
        output_dir: str,
        target_vocab_size: int,
    ):
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        m_path = resolve_model_path(model_path)
        if out_path.resolve() == m_path.resolve():
            raise ValueError("Output directory must differ from the source model directory")
        reader = SafetensorsReader(m_path)
        writer = SafetensorsWriter(out_path)

        if target_vocab_size <= 0:
            reader.close()
            raise ValueError("target_vocab_size must be positive")
        current_vocab = None
        for key in reader.weight_map:
            if is_vocab_tensor(key):
                t = reader.get_tensor(key)
                if t is not None:
                    current_vocab = t.shape[0]
                    break
        if current_vocab is None:
            reader.close()
            raise ValueError(f"No vocabulary tensors found in {m_path}")
        if target_vocab_size >= current_vocab:
            reader.close()
            raise ValueError(
                f"target_vocab_size {target_vocab_size} must be smaller than current {current_vocab}"
            )

        console.print(f"[bold cyan]Truncating vocabulary of {m_path} to {target_vocab_size}...[/bold cyan]")
        console.print(
            "[yellow]Note: tokenizer files are copied unchanged; verify that the tokenizer "
            "vocabulary matches the truncated tensors.[/yellow]"
        )
        total_bytes = 0

        with create_merge_progress() as progress:
            task = progress.add_task("[cyan]Truncating vocabulary tensors...", total=len(reader.weight_map))

            for key in reader.weight_map.keys():
                progress.update(task, advance=1, description=f"[cyan]{key[:35]}")
                t = reader.get_tensor(key)
                if t is None:
                    continue

                if is_vocab_tensor(key) and t.shape[0] > target_vocab_size:
                    t_trunc = t[:target_vocab_size].contiguous()
                    writer.add_tensor(key, t_trunc)
                    total_bytes += t_trunc.numel() * t_trunc.element_size()
                else:
                    writer.add_tensor(key, t)
                    total_bytes += t.numel() * t.element_size()

        writer.finalize(total_size=total_bytes)
        copy_model_metadata(m_path, out_path, overwrite_config=True)

        from polymerge.io.metadata import edit_config

        def _mutate(cfg: dict):
            cfg["vocab_size"] = target_vocab_size
            sub = cfg.get("text_config")
            if isinstance(sub, dict):
                sub["vocab_size"] = target_vocab_size

        edit_config(out_path, _mutate)

        reader.close()
        console.print(f"[bold green]✓ Vocabulary truncated to {target_vocab_size}![/bold green]")
