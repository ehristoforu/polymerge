import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file, load_file


def _write_model(path: Path, tensors: dict, config: dict):
    path.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path / "model.safetensors"))
    with open(path / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f)


def _load_all(path: Path) -> dict:
    merged = {}
    for sf in sorted(path.glob("*.safetensors")):
        merged.update(load_file(str(sf)))
    return merged


class TestGigaChat4Prune(unittest.TestCase):
    def test_prune_moe_experts_updates_bias_and_count(self):
        from polymerge.prune import ModelPruner

        hidden, moe_int, E = 8, 4, 6
        target = 3
        t = {}
        t["model.embed_tokens.weight"] = torch.randn(16, hidden, dtype=torch.bfloat16)
        t["model.norm.weight"] = torch.ones(hidden, dtype=torch.bfloat16)
        # layer 0 is dense (first_k_dense_replace)
        t["model.layers.0.mlp.gate_proj.weight"] = torch.randn(16, hidden, dtype=torch.bfloat16)
        t["model.layers.0.mlp.up_proj.weight"] = torch.randn(16, hidden, dtype=torch.bfloat16)
        t["model.layers.0.mlp.down_proj.weight"] = torch.randn(hidden, 16, dtype=torch.bfloat16)
        for layer in (1, 2):
            p = f"model.layers.{layer}.mlp"
            # distinct row norms so pruning selection is well-defined
            gate = torch.randn(E, hidden, dtype=torch.bfloat16)
            gate *= torch.arange(1, E + 1, dtype=torch.float32).unsqueeze(1)
            t[f"{p}.gate.weight"] = gate
            t[f"{p}.gate.e_score_correction_bias"] = torch.arange(E, dtype=torch.bfloat16)
            for proj, shp in (("gate_proj", (moe_int, hidden)), ("up_proj", (moe_int, hidden)), ("down_proj", (hidden, moe_int))):
                t[f"{p}.shared_experts.{proj}.weight"] = torch.randn(*shp, dtype=torch.bfloat16)
                for e in range(E):
                    t[f"{p}.experts.{e}.{proj}.weight"] = torch.randn(*shp, dtype=torch.bfloat16)
        cfg = {"model_type": "gigachat4", "architectures": ["GigaChat4ForCausalLM"],
               "n_routed_experts": E, "num_hidden_layers": 3, "hidden_size": hidden}

        with tempfile.TemporaryDirectory() as d:
            src, out = Path(d) / "src", Path(d) / "out"
            _write_model(src, t, cfg)
            ModelPruner.prune_moe_experts(str(src), str(out), target_experts=target)
            res = _load_all(out)
            with open(out / "config.json", encoding="utf-8") as f:
                rcfg = json.load(f)

        self.assertEqual(rcfg["n_routed_experts"], target)
        for layer in (1, 2):
            p = f"model.layers.{layer}.mlp"
            self.assertEqual(tuple(res[f"{p}.gate.weight"].shape), (target, hidden))
            self.assertEqual(tuple(res[f"{p}.gate.e_score_correction_bias"].shape), (target,))
            expert_ids = {k.split(".")[5] for k in res if k.startswith(f"{p}.experts.")}
            self.assertEqual(expert_ids, {str(i) for i in range(target)})
            # shared expert preserved untouched
            self.assertEqual(tuple(res[f"{p}.shared_experts.gate_proj.weight"].shape), (moe_int, hidden))


class TestGigaChat4MoeAssemble(unittest.TestCase):
    def test_assemble_target_format_gigachat4(self):
        from polymerge.moe import MoEAssembler

        hidden, hidden_int = 8, 16
        base = {
            "model.embed_tokens.weight": torch.randn(16, hidden, dtype=torch.bfloat16),
            "model.norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
            "lm_head.weight": torch.randn(16, hidden, dtype=torch.bfloat16),
        }
        for layer in (0, 1):
            p = f"model.layers.{layer}.mlp"
            base[f"{p}.gate_proj.weight"] = torch.randn(hidden_int, hidden, dtype=torch.bfloat16)
            base[f"{p}.up_proj.weight"] = torch.randn(hidden_int, hidden, dtype=torch.bfloat16)
            base[f"{p}.down_proj.weight"] = torch.randn(hidden, hidden_int, dtype=torch.bfloat16)
        base_cfg = {"model_type": "llama", "architectures": ["LlamaForCausalLM"], "num_hidden_layers": 2}

        experts = []
        for _ in range(2):
            e = {}
            for layer in (0, 1):
                p = f"model.layers.{layer}.mlp"
                e[f"{p}.gate_proj.weight"] = torch.randn(hidden_int, hidden, dtype=torch.bfloat16)
                e[f"{p}.up_proj.weight"] = torch.randn(hidden_int, hidden, dtype=torch.bfloat16)
                e[f"{p}.down_proj.weight"] = torch.randn(hidden, hidden_int, dtype=torch.bfloat16)
            experts.append(e)

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            bdir = d / "base"
            _write_model(bdir, base, base_cfg)
            edis = []
            for i, e in enumerate(experts):
                ep = d / f"exp{i}"
                _write_model(ep, e, base_cfg)
                edis.append(str(ep))
            out = d / "out"
            MoEAssembler(str(bdir), edis, target_format="gigachat4").assemble(str(out))
            res = _load_all(out)
            with open(out / "config.json", encoding="utf-8") as f:
                rcfg = json.load(f)

        self.assertEqual(rcfg["model_type"], "gigachat4")
        self.assertEqual(rcfg["architectures"], ["GigaChat4ForCausalLM"])
        self.assertEqual(rcfg["n_routed_experts"], 2)
        self.assertEqual(rcfg["num_experts_per_tok"], 2)
        self.assertEqual(rcfg["n_shared_experts"], 1)
        for layer in (0, 1):
            p = f"model.layers.{layer}.mlp"
            self.assertEqual(tuple(res[f"{p}.gate.weight"].shape), (2, hidden))
            self.assertEqual(tuple(res[f"{p}.gate.e_score_correction_bias"].shape), (2,))
            self.assertIn(f"{p}.shared_experts.gate_proj.weight", res)  # plural, GigaChat4 style
            self.assertIn(f"{p}.experts.0.gate_proj.weight", res)
            self.assertIn(f"{p}.experts.1.down_proj.weight", res)


class TestGigaChat4MoEMerge(unittest.TestCase):
    def test_linear_merge_two_moe_checkpoints(self):
        from polymerge.config import MergeConfig
        from polymerge.engine import MergeEngine

        hidden, moe_int, E = 8, 4, 3
        def make(scale):
            t = {
                "model.embed_tokens.weight": torch.randn(16, hidden, dtype=torch.bfloat16) * scale,
                "lm_head.weight": torch.randn(16, hidden, dtype=torch.bfloat16),
                "model.norm.weight": torch.ones(hidden, dtype=torch.bfloat16),
            }
            for layer in (0, 1):
                p = f"model.layers.{layer}.mlp"
                t[f"{p}.gate.weight"] = torch.randn(E, hidden, dtype=torch.bfloat16)
                t[f"{p}.gate.e_score_correction_bias"] = torch.zeros(E, dtype=torch.bfloat16)
                for proj, shp in (("gate_proj", (moe_int, hidden)), ("up_proj", (moe_int, hidden)), ("down_proj", (hidden, moe_int))):
                    t[f"{p}.shared_experts.{proj}.weight"] = torch.randn(*shp, dtype=torch.bfloat16) * scale
                    for e in range(E):
                        t[f"{p}.experts.{e}.{proj}.weight"] = torch.randn(*shp, dtype=torch.bfloat16) * scale
            return t
        cfg_json = {"model_type": "gigachat4", "architectures": ["GigaChat4ForCausalLM"],
                    "n_routed_experts": E, "num_hidden_layers": 2, "hidden_size": hidden}
        a, b = make(1.0), make(3.0)

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            adir, bdir, out = d / "a", d / "b", d / "out"
            _write_model(adir, a, cfg_json)
            _write_model(bdir, b, cfg_json)
            merge_cfg = {"merge_method": "linear", "base_model": str(adir),
                         "models": [{"model": str(adir), "weight": 0.5}, {"model": str(bdir), "weight": 0.5}]}
            cfg_path = d / "cfg.yaml"
            import yaml
            cfg_path.write_text(yaml.safe_dump(merge_cfg))
            MergeEngine(MergeConfig.from_yaml(str(cfg_path))).run(str(out))
            res = _load_all(out)

        # experts averaged, and GigaChat4 routing bias / shared_experts survive the merge
        expected = ((a["model.layers.0.mlp.experts.0.gate_proj.weight"].float() + b["model.layers.0.mlp.experts.0.gate_proj.weight"].float()) / 2)
        self.assertTrue(torch.allclose(res["model.layers.0.mlp.experts.0.gate_proj.weight"].float(), expected, atol=1e-2))
        self.assertIn("model.layers.1.mlp.gate.e_score_correction_bias", res)
        self.assertEqual(tuple(res["model.layers.1.mlp.shared_experts.up_proj.weight"].shape), (moe_int, hidden))


if __name__ == "__main__":
    unittest.main()
