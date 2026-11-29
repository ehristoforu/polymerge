import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file, load_file


def _load_all(path: Path) -> dict:
    merged = {}
    for sf in sorted(path.glob("*.safetensors")):
        merged.update(load_file(str(sf)))
    return merged


class TestPruneBlockSparseMoe(unittest.TestCase):
    """Regression: Mixtral uses `block_sparse_moe.experts.<e>.w1/w2/w3`, not `mlp.experts`.
    Pruning must derive the expert prefix from the router, not hardcode `.mlp.experts.`."""

    def test_mixtral_style_experts_are_pruned(self):
        from polymerge.prune import ModelPruner

        hidden, inter, E, target = 8, 4, 6, 3
        t = {
            "model.embed_tokens.weight": torch.randn(16, hidden, dtype=torch.bfloat16),
            "model.norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
        }
        for layer in (0, 1):
            p = f"model.layers.{layer}.block_sparse_moe"
            gate = torch.randn(E, hidden, dtype=torch.bfloat16)
            gate *= torch.arange(1, E + 1, dtype=torch.float32).unsqueeze(1)
            t[f"{p}.gate.weight"] = gate
            for e in range(E):
                t[f"{p}.experts.{e}.w1.weight"] = torch.randn(inter, hidden, dtype=torch.bfloat16)
                t[f"{p}.experts.{e}.w2.weight"] = torch.randn(hidden, inter, dtype=torch.bfloat16)
                t[f"{p}.experts.{e}.w3.weight"] = torch.randn(inter, hidden, dtype=torch.bfloat16)
        cfg = {"model_type": "mixtral", "architectures": ["MixtralForCausalLM"],
               "num_local_experts": E, "num_hidden_layers": 2, "hidden_size": hidden}

        with tempfile.TemporaryDirectory() as d:
            src, out = Path(d) / "src", Path(d) / "out"
            src.mkdir()
            save_file(t, str(src / "model.safetensors"))
            (src / "config.json").write_text(json.dumps(cfg))
            ModelPruner.prune_moe_experts(str(src), str(out), target_experts=target)
            res = _load_all(out)
            rcfg = json.loads((out / "config.json").read_text())

        self.assertEqual(rcfg["num_local_experts"], target)
        for layer in (0, 1):
            p = f"model.layers.{layer}.block_sparse_moe"
            self.assertEqual(tuple(res[f"{p}.gate.weight"].shape), (target, hidden))
            ids = {k.split(".")[5] for k in res if k.startswith(f"{p}.experts.")}
            self.assertEqual(ids, {str(i) for i in range(target)})
            self.assertIn(f"{p}.experts.0.w1.weight", res)


if __name__ == "__main__":
    unittest.main()
