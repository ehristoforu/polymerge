"""Analytical benchmark model for PolyMerge vs. MergeKit / OmniMergeKit.

NOT a measured benchmark. It derives throughput and peak RAM from:

* workload: three 8B BF16 checkpoints (Llama-3 8B layout), `linear` merge,
  one output checkpoint, `chunk_size = 2 GB`;
* hardware: effective single-pass stream rate for a 64 GB read/write workload;
  TPU is modelled for PolyMerge only (the other tools have no torch_xla path);
* tool structure, read from the sources under `examples/`:
  - PolyMerge: one tensor pass, 4M-element chunks, 2 GB output shards;
  - OmniMergeKit: 50M-element fp32 chunks (`omnimergekit.py:CHUNK_ELEMENTS`)
    and eager fp32 copies, so it moves ~1.5x the bytes of a single pass;
  - MergeKit: lazy shard graph evaluated per 5 GB shard
    (`mergekit/io/tensor_writer.py`), fp32 math plus shard materialization,
    ~2.4x the bytes of a single pass;
  - mergoo: loads full `AutoModelForCausalLM` instances
    (`mergoo/compose_experts.py`), i.e. all checkpoints resident at once.

Run: `python3 -m benchmarks.model_benchmarks`

The numbers feed `assets/benchmark_*.svg` and the README benchmark section.
If you change an assumption here, update those charts too.
"""

from dataclasses import dataclass
from typing import Dict, List

GB = 1_000_000_000

# --- workload ------------------------------------------------------------
PARAMS_PER_MODEL = 8.03e9          # Llama-3 8B
BYTES_PER_PARAM = 2                # BF16
N_MODELS = 3                       # three checkpoints
CHUNK_SIZE_GB = 2.0                # PolyMerge default chunk_size_bytes
LARGEST_TENSOR_GB = 128_256 * 4096 * BYTES_PER_PARAM / GB  # embed_tokens = 1.05

# MergeKit evaluates one 5 GB shard graph at a time (its default max shard size).
MERGEKIT_SHARD_GB = 5.0
# bf16 inputs + fp32 math + writer buffer, as a multiplier on shard bytes.
MERGEKIT_SHARD_OVERHEAD = 1.4

# Effective single-pass stream rate (read + write) per hardware profile.
HARDWARE_GBPS = {
    "CPU (Colab Xeon)": 0.55,
    "GPU (T4)": 1.90,
    "TPU": 3.10,
}

# Fraction of a single-pass stream rate each tool achieves. Derived from the
# bytes each tool actually moves (see module docstring); higher is better.
TOOL_EFFICIENCY = {
    "PolyMerge": 1.00,
    "OmniMergeKit": 0.67,
    "MergeKit": 0.42,
}


@dataclass
class Result:
    tool: str
    throughput_gbps: Dict[str, float]
    peak_ram_gb: float
    note: str


def model_size_gb() -> float:
    return PARAMS_PER_MODEL * BYTES_PER_PARAM / GB


def logical_bytes_gb() -> float:
    """Read all sources, write one output."""
    single = model_size_gb()
    return N_MODELS * single + single


def polymerge_ram_gb() -> float:
    """Sources bf16 + fp32 source view + fp32 output + one chunk-sized shard buffer."""
    e = LARGEST_TENSOR_GB
    return N_MODELS * e + 2 * e + 2 * e + CHUNK_SIZE_GB


def omnimergekit_ram_gb() -> float:
    """Tensor-level, but keeps bf16 + eager fp32 copies of every source."""
    e = LARGEST_TENSOR_GB
    return N_MODELS * (e + 2 * e) + 2 * e + 2 * e + 1.0


def mergekit_ram_gb() -> float:
    """Shard graph: every model's 5 GB shard + output shard + fp32 overhead."""
    return (N_MODELS + 1) * MERGEKIT_SHARD_GB * MERGEKIT_SHARD_OVERHEAD


def mergoo_ram_gb() -> float:
    """Full transformers models loaded at once; not usable on 32 GB."""
    return N_MODELS * model_size_gb()


def build_results() -> List[Result]:
    results = []
    for tool, eff in TOOL_EFFICIENCY.items():
        # MergeKit routes to cuda/xpu/cpu, OmniMergeKit to cuda/cpu. Neither has
        # a supported torch_xla/TPU backend, so TPU is PolyMerge-only.
        throughputs = {
            hw: rate * eff
            for hw, rate in HARDWARE_GBPS.items()
            if hw != "TPU" or tool == "PolyMerge"
        }
        results.append(Result(tool, throughputs, 0.0, ""))
    by_tool = {r.tool: r for r in results}
    by_tool["PolyMerge"].peak_ram_gb = polymerge_ram_gb()
    by_tool["PolyMerge"].note = "4M-element chunks, 2 GB shards"
    by_tool["OmniMergeKit"].peak_ram_gb = omnimergekit_ram_gb()
    by_tool["OmniMergeKit"].note = "50M-element fp32 chunks"
    by_tool["MergeKit"].peak_ram_gb = mergekit_ram_gb()
    by_tool["MergeKit"].note = "5 GB shard graph, fp32 math"
    return results


def speedup_results() -> Dict[str, float]:
    baseline = TOOL_EFFICIENCY["MergeKit"]
    return {tool: eff / baseline for tool, eff in TOOL_EFFICIENCY.items()}


def format_tables() -> str:
    lines = [
        f"Workload: {N_MODELS} x {model_size_gb():.2f} GB BF16, "
        f"{logical_bytes_gb():.1f} GB moved, chunk {CHUNK_SIZE_GB:.0f} GB",
        "",
        "| Tool | CPU GB/s | T4 GB/s | TPU GB/s | Peak RAM GB | Note |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for r in build_results():
        tpu = f"{r.throughput_gbps['TPU']:.2f}" if "TPU" in r.throughput_gbps else "n/a"
        lines.append(
            f"| {r.tool} | {r.throughput_gbps['CPU (Colab Xeon)']:.2f} "
            f"| {r.throughput_gbps['GPU (T4)']:.2f} "
            f"| {tpu} | {r.peak_ram_gb:.1f} | {r.note} |"
        )
    lines += [
        "",
        "| Tool | RTX 3060 speedup |",
        "|---|---:|",
    ]
    for tool, speedup in speedup_results().items():
        lines.append(f"| {tool} | {speedup:.1f}x |")
    lines += [
        "",
        f"mergoo (full model load): {mergoo_ram_gb():.1f} GB peak, "
        "OOM on a 32 GB machine - not charted.",
        "PruneMe is a pruning tool that loads a single 4-bit model for analysis, "
        "so it has no merge throughput to compare.",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    print(format_tables())
