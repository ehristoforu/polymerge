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


def _write(path: Path, tensors: dict, config: dict):
    path.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path / "model.safetensors"))
    (path / "config.json").write_text(json.dumps(config))


class TestFP8Merge(unittest.TestCase):
    def test_fp8_dequantized_before_merge(self):
        from polymerge.config import MergeConfig
        from polymerge.engine import MergeEngine

        hidden = 8
        # explicit FP8 weights + block inverse scales
        a_f = torch.linspace(-2, 2, 4 * hidden).reshape(4, hidden)
        b_f = torch.linspace(-1, 3, 4 * hidden).reshape(4, hidden)
        a8 = a_f.to(torch.float8_e4m3fn)
        b8 = b_f.to(torch.float8_e4m3fn)
        sa = torch.tensor([[0.5]], dtype=torch.float32)
        sb = torch.tensor([[2.0]], dtype=torch.float32)

        def model(weight, scale, tag):
            return {
                "model.embed_tokens.weight": torch.randn(16, hidden, dtype=torch.bfloat16),
                "model.layers.0.self_attn.in_proj_qkvz.weight": weight,
                "model.layers.0.self_attn.in_proj_qkvz.weight_scale_inv": scale,
            }

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            adir, bdir, out = d / "a", d / "b", d / "out"
            cfg = {"model_type": "gigachat4", "architectures": ["GigaChat4ForCausalLM"],
                   "quantization_config": {"quant_method": "fp8", "weight_block_size": [128, 128]}}
            _write(adir, model(a8, sa, "a"), cfg)
            _write(bdir, model(b8, sb, "b"), cfg)
            merge = {"merge_method": "linear", "base_model": str(adir),
                     "models": [{"model": str(adir), "weight": 0.5}, {"model": str(bdir), "weight": 0.5}],
                     "dtype": "bfloat16"}
            (d / "c.yaml").write_text(json.dumps(merge))
            MergeEngine(MergeConfig.from_yaml(str(d / "c.yaml"))).run(str(out))
            res = _load_all(out)

        key = "model.layers.0.self_attn.in_proj_qkvz.weight"
        # no stale fp8 scale survives
        self.assertFalse(any(k.endswith("_scale_inv") for k in res))
        self.assertEqual(res[key].dtype, torch.bfloat16)
        expected = ((a8.float() * 0.5) + (b8.float() * 2.0)) / 2.0
        self.assertTrue(torch.allclose(res[key].float(), expected, atol=1e-2))


class TestSlerpNormalized(unittest.TestCase):
    def test_slerp_weights_normalized_and_clamped(self):
        from polymerge.methods import SlerpMerge
        t0 = torch.linspace(-1, 1, 16, dtype=torch.float32)
        t1 = 2.0 * t0  # colinear -> exact linear interpolation branch
        out = SlerpMerge().merge(None, [t0, t1], [1.0, 3.0], [1.0, 1.0], {})
        t = 3.0 / 4.0  # normalized, clamped
        expected = (1 - t) * t0 + t * t1
        self.assertTrue(torch.allclose(out, expected, atol=1e-5))


class TestMoEAssembleValidation(unittest.TestCase):
    def _model(self, hidden, inter, include_down=True):
        t = {"model.layers.0.mlp.gate_proj.weight": torch.randn(inter, hidden, dtype=torch.bfloat16),
             "model.layers.0.mlp.up_proj.weight": torch.randn(inter, hidden, dtype=torch.bfloat16)}
        if include_down:
            t["model.layers.0.mlp.down_proj.weight"] = torch.randn(hidden, inter, dtype=torch.bfloat16)
        return t

    def test_missing_expert_tensor_raises(self):
        from polymerge.moe import MoEAssembler
        hidden, inter = 8, 16
        cfg = {"model_type": "llama", "architectures": ["LlamaForCausalLM"], "num_hidden_layers": 1}
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            base = d / "base"
            _write(base, self._model(hidden, inter), cfg)
            good = d / "good"
            _write(good, self._model(hidden, inter), cfg)
            bad = d / "bad"
            _write(bad, self._model(hidden, inter, include_down=False), cfg)
            with self.assertRaises(ValueError):
                MoEAssembler(str(base), [str(good), str(bad)], target_format="gigachat4").assemble(str(d / "out"))


if __name__ == "__main__":
    unittest.main()
