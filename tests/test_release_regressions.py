import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from safetensors.torch import save_file, load_file


def _write(path: Path, tensors: dict, config: dict):
    path.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path / "model.safetensors"))
    (path / "config.json").write_text(json.dumps(config))


def _load_all(path: Path) -> dict:
    merged = {}
    for sf in sorted(path.glob("*.safetensors")):
        merged.update(load_file(str(sf)))
    return merged


class TestConfigValidation(unittest.TestCase):
    def test_density_out_of_range_rejected(self):
        from polymerge.config import MergeConfig
        for bad in (0.0, -0.5, 1.5):
            with self.assertRaises(ValueError):
                MergeConfig.from_yaml(json.dumps({"models": [{"model": "x", "density": bad}]}))

    def test_unknown_dtype_rejected(self):
        from polymerge.config import MergeConfig
        with self.assertRaises(ValueError):
            MergeConfig.from_yaml(json.dumps({"dtype": "float64"}))

    def test_seed_parsed(self):
        from polymerge.config import MergeConfig
        cfg = MergeConfig.from_yaml(json.dumps({"seed": 7}))
        self.assertEqual(cfg.seed, 7)


class TestMethodValidation(unittest.TestCase):
    def test_linear_zero_weight_sum_rejected(self):
        from polymerge.methods import LinearMerge
        t = torch.randn(16)
        with self.assertRaises(ValueError):
            LinearMerge().merge(None, [t, t], [1.0, -1.0], [1.0, 1.0], {})

    def test_slerp_three_models_rejected(self):
        from polymerge.methods import SlerpMerge
        t = torch.randn(16)
        with self.assertRaises(ValueError):
            SlerpMerge().merge(None, [t, t, t], [0.3, 0.3, 0.4], [1.0, 1.0, 1.0], {})

    def test_nuslerp_rejects_three_and_clamps(self):
        from polymerge.methods.advanced import NuSlerpMerge
        t = torch.randn(16)
        with self.assertRaises(ValueError):
            NuSlerpMerge().merge(None, [t, t, t], [1, 1, 1], [1, 1, 1], {})
        # negative weights must not extrapolate past the endpoints
        out = NuSlerpMerge().merge(None, [t, -t], [1.0, -1.0], [1, 1], {})
        self.assertTrue(torch.isfinite(out).all())


class TestDellaNoBlowUp(unittest.TestCase):
    def test_tiny_density_stays_finite(self):
        from polymerge.methods import DellaMerge
        torch.manual_seed(0)
        base = torch.zeros(512)
        src = torch.randn(512) * 0.1
        out = DellaMerge().merge(base, [src], [1.0], [0.01], {})
        self.assertTrue(torch.isfinite(out).all())
        self.assertLess(out.abs().max().item(), 10.0)

    def test_dense_probability_keeps_values_bounded(self):
        from polymerge.methods import DellaMerge
        torch.manual_seed(0)
        base = torch.zeros(512)
        src = torch.randn(512)
        out = DellaMerge().merge(base, [src], [1.0], [0.5], {})
        self.assertTrue(torch.isfinite(out).all())
        self.assertLess(out.abs().max().item(), 20.0)


class TestStackedMethodsNumerics(unittest.TestCase):
    def test_ties_deterministic_seed(self):
        from polymerge.methods import DareTiesMerge
        torch.manual_seed(0)
        base = torch.zeros(1024)
        a = torch.randn(1024)
        b = torch.randn(1024)
        params = {"seed": 11, "tensor_tag": 5}
        out1 = DareTiesMerge().merge(base, [a, b], [0.5, 0.5], [0.5, 0.5], dict(params))
        out2 = DareTiesMerge().merge(base, [a, b], [0.5, 0.5], [0.5, 0.5], dict(params))
        self.assertTrue(torch.equal(out1, out2))

    def test_model_stock_two_sources(self):
        from polymerge.methods import ModelStockMerge, SCEMerge
        base = torch.zeros(128)
        a = torch.randn(128)
        b = a.clone()  # identical deltas -> gamma == 1 -> delta recovered
        out = ModelStockMerge().merge(base, [a, b], [1, 1], [1, 1], {})
        self.assertTrue(torch.allclose(out, a, atol=1e-5))
        sce = SCEMerge().merge(base, [a, b], [1, 1], [1, 1], {})
        self.assertTrue(torch.allclose(sce, a, atol=1e-5))

    def test_omnimerge_finite_with_density(self):
        from polymerge.methods import OmnimergeV2Merge
        torch.manual_seed(0)
        base = torch.zeros(256)
        a, b = torch.randn(256), torch.randn(256)
        out = OmnimergeV2Merge().merge(base, [a, b], [0.5, 0.5], [0.5, 0.5], {"seed": 3})
        self.assertTrue(torch.isfinite(out).all())
        # EMR disabled path
        out2 = OmnimergeV2Merge().merge(
            base, [a, b], [0.5, 0.5], [0.5, 0.5], {"seed": 3, "features": ["obim", "darex"]}
        )
        self.assertTrue(torch.isfinite(out2).all())

    def test_chunk_boundary_path(self):
        from polymerge.methods import DareTiesMerge
        import polymerge.methods as methods
        old = methods._CHUNK_ELEMS
        methods._CHUNK_ELEMS = 7
        try:
            base = torch.zeros(50)
            a, b = torch.randn(50), torch.randn(50)
            out = DareTiesMerge().merge(base, [a, b], [0.5, 0.5], [0.5, 0.5], {"seed": 1})
        finally:
            methods._CHUNK_ELEMS = old
        self.assertEqual(out.shape, base.shape)
        self.assertTrue(torch.isfinite(out).all())


class TestEngineReleaseFixes(unittest.TestCase):
    def _model(self, seed, hidden=8, extra=None):
        torch.manual_seed(seed)
        t = {"model.embed_tokens.weight": torch.randn(16, hidden, dtype=torch.bfloat16)}
        t.update(extra or {})
        return t

    def test_fp8_output_config_loses_quantization_hint(self):
        from polymerge.config import MergeConfig
        from polymerge.engine import MergeEngine

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            w = torch.linspace(-1, 1, 16).reshape(4, 4)
            tensors = {
                "model.layers.0.q_proj.weight": w.to(torch.float8_e4m3fn),
                "model.layers.0.q_proj.weight_scale_inv": torch.tensor([[1.0]]),
            }
            cfg = {"quantization_config": {"quant_method": "fp8"}}
            _write(d / "a", tensors, cfg)
            _write(d / "b", tensors, cfg)
            merge = {"merge_method": "linear", "base_model": str(d / "a"),
                     "models": [{"model": str(d / "b"), "weight": 1.0}], "dtype": "float32"}
            (d / "c.yaml").write_text(json.dumps(merge))
            MergeEngine(MergeConfig.from_yaml(str(d / "c.yaml"))).run(str(d / "out"))
            out_cfg = json.loads((d / "out" / "config.json").read_text())
            self.assertNotIn("quantization_config", out_cfg)
            self.assertFalse((d / "out" / ".polymerge_tmp").exists())

    def test_skip_pattern_keeps_source_only_tensor(self):
        from polymerge.config import MergeConfig
        from polymerge.engine import MergeEngine

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            _write(d / "base", {"model.layers.0.q_proj.weight": torch.randn(4, 4)}, {})
            _write(d / "src", {
                "model.layers.0.q_proj.weight": torch.randn(4, 4),
                "model.layers.0.extra.weight": torch.randn(4, 4),
            }, {})
            cfg = {"merge_method": "linear", "base_model": str(d / "base"),
                   "models": [{"model": str(d / "src"), "weight": 1.0}],
                   "skip_patterns": ["extra"], "dtype": "float32"}
            MergeEngine(MergeConfig.from_yaml(json.dumps(cfg))).run(str(d / "out"))
            self.assertIn("model.layers.0.extra.weight", _load_all(d / "out"))

    def test_seeded_merge_is_reproducible(self):
        from polymerge.config import MergeConfig
        from polymerge.engine import MergeEngine

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            _write(d / "base", self._model(1), {})
            _write(d / "a", self._model(2), {})
            _write(d / "b", self._model(3), {})
            cfg = {"merge_method": "dare_ties", "base_model": str(d / "base"), "seed": 9,
                   "models": [{"model": str(d / "a"), "weight": 0.5, "density": 0.5},
                              {"model": str(d / "b"), "weight": 0.5, "density": 0.5}],
                   "dtype": "float32"}
            for name in ("out1", "out2"):
                MergeEngine(MergeConfig.from_yaml(json.dumps(cfg))).run(str(d / name))
            t1 = _load_all(d / "out1")["model.embed_tokens.weight"]
            t2 = _load_all(d / "out2")["model.embed_tokens.weight"]
            self.assertTrue(torch.equal(t1, t2))

    def test_staged_outputs_do_not_pollute_final_dir(self):
        from polymerge.config import MergeConfig
        from polymerge.engine import MergeEngine

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            _write(d / "a", self._model(1), {})
            _write(d / "b", self._model(2), {})
            _write(d / "c", self._model(3), {})
            cfg = MergeConfig(
                merge_method="linear", base_model=str(d / "a"), dtype="float32",
                staged=True,
                stages=[
                    {"name": "one", "merge_method": "linear", "base_model": str(d / "a"),
                     "models": [{"model": str(d / "b"), "weight": 1.0}]},
                    {"name": "two", "merge_method": "linear", "use_previous_output_as_base": True,
                     "models": [{"model": str(d / "c"), "weight": 1.0}]},
                ],
            )
            MergeEngine(cfg).run(str(d / "out"))
            self.assertTrue((d / "out" / "model.safetensors").exists())
            self.assertFalse((d / "out" / "stage_1").exists())
            self.assertFalse((d / "out_stages").exists())

    def test_staged_inherits_device(self):
        from polymerge.config import MergeConfig
        from polymerge.engine import MergeEngine

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            _write(d / "a", self._model(1), {})
            _write(d / "b", self._model(2), {})
            cfg = MergeConfig(
                merge_method="linear", base_model=str(d / "a"), dtype="float32", device="cpu",
                ignore_vision=False,
                staged=True,
                stages=[{"merge_method": "linear", "base_model": str(d / "a"),
                         "models": [{"model": str(d / "b"), "weight": 1.0}]}],
            )
            seen = []

            class _Recorder(MergeEngine):
                def __init__(self, inner):
                    super().__init__(inner)
                    seen.append(inner)

            with mock.patch("polymerge.engine.MergeEngine", _Recorder):
                MergeEngine(cfg).run(str(d / "out"))
            stage_cfgs = [s for s in seen if s.staged is False]
            self.assertTrue(stage_cfgs)
            self.assertEqual(stage_cfgs[-1].device, "cpu")
            self.assertFalse(stage_cfgs[-1].ignore_vision)
            self.assertEqual(stage_cfgs[-1].dtype, "float32")
            self.assertEqual(stage_cfgs[-1].chunk_size_bytes, cfg.chunk_size_bytes)


class TestPruneReleaseFixes(unittest.TestCase):
    def _vlm(self, path: Path):
        tensors = {"model.embed_tokens.weight": torch.randn(16, 8)}
        for l in range(6):
            for n in ("self_attn.q_proj", "self_attn.o_proj", "mlp.down_proj", "mlp.gate_proj", "mlp.up_proj"):
                tensors[f"model.layers.{l}.{n}.weight"] = torch.randn(8, 8)
        tensors["visual.blocks.0.attn.qkv.weight"] = torch.randn(8, 8)
        _write(path, tensors, {
            "model_type": "qwen2_vl",
            "architectures": ["Qwen2VLForConditionalGeneration"],
            "num_hidden_layers": 6,
            "vision_config": {"depth": 2},
        })

    def test_vlm_prune_sanitizes_config(self):
        from polymerge.prune import ModelPruner
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self._vlm(d / "src")
            ModelPruner.prune_dense_layers(str(d / "src"), str(d / "out"), drop_layers=[2])
            cfg = json.loads((d / "out" / "config.json").read_text())
            self.assertNotIn("vision_config", cfg)
            self.assertEqual(cfg["model_type"], "qwen2")
            self.assertEqual(cfg["architectures"], ["Qwen2ForCausalLM"])
            self.assertEqual(cfg["num_hidden_layers"], 5)
            self.assertFalse(any("visual." in k for k in _load_all(d / "out")))

    def test_prune_moe_rejects_bad_target(self):
        from polymerge.prune import ModelPruner
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            gate = torch.randn(4, 8)
            tensors = {"model.layers.1.mlp.gate.weight": gate}
            for e in range(4):
                tensors[f"model.layers.1.mlp.experts.{e}.gate_proj.weight"] = torch.randn(8, 8)
            _write(d / "src", tensors, {"num_experts": 4})
            with self.assertRaises(ValueError):
                ModelPruner.prune_moe_experts(str(d / "src"), str(d / "out"), target_experts=0)
            with self.assertRaises(ValueError):
                ModelPruner.prune_moe_experts(str(d / "src"), str(d / "out"), target_experts=9)


class TestSlicerReleaseFixes(unittest.TestCase):
    def test_empty_slices_rejected(self):
        from polymerge.slicer import LayerSlicer
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                LayerSlicer([]).execute(str(Path(d) / "out"))

    def test_incompatible_shapes_rejected(self):
        from polymerge.slicer import LayerSlicer
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            _write(d / "a", {"model.layers.0.mlp.down_proj.weight": torch.randn(8, 8)}, {})
            _write(d / "b", {"model.layers.0.mlp.down_proj.weight": torch.randn(8, 16)}, {})
            slicer = LayerSlicer([
                {"sources": [{"model": str(d / "a"), "layer_range": [0, 1]}]},
                {"sources": [{"model": str(d / "b"), "layer_range": [0, 1]}]},
            ])
            with self.assertRaises(ValueError):
                slicer.execute(str(d / "out"))


class TestTokenizerReleaseFixes(unittest.TestCase):
    def test_nested_vocab_paths_match(self):
        from polymerge.tokenizer import is_vocab_tensor
        self.assertTrue(is_vocab_tensor("model.language_model.embed_tokens.weight"))
        self.assertTrue(is_vocab_tensor("lm_head.weight"))
        self.assertFalse(is_vocab_tensor("model.layers.0.self_attn.q_proj.weight"))

    def test_alignment_copies_wider_source_rows(self):
        from polymerge.tokenizer import TokenizerTool
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            base_embed = torch.arange(8 * 4, dtype=torch.float32).reshape(8, 4)
            src_embed = torch.arange(12 * 4, dtype=torch.float32).reshape(12, 4) + 1000
            _write(d / "base", {"model.embed_tokens.weight": base_embed}, {"vocab_size": 8})
            _write(d / "src", {"model.embed_tokens.weight": src_embed}, {"vocab_size": 12})
            TokenizerTool.align_vocabularies(str(d / "base"), [str(d / "src")], str(d / "out"), pad_to_multiple_of=None)
            out = _load_all(d / "out")["model.embed_tokens.weight"]
            self.assertEqual(tuple(out.shape), (12, 4))
            self.assertTrue(torch.equal(out[8:12], src_embed[8:12]))
            self.assertEqual(json.loads((d / "out" / "config.json").read_text())["vocab_size"], 12)


class TestEvolutionReleaseFixes(unittest.TestCase):
    def test_keeps_only_best_candidate(self):
        from polymerge.evolve import EvolutionOptimizer

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            cfg = d / "cfg.yaml"
            cfg.write_text(json.dumps({"merge_method": "linear", "models": [{"model": "x"}]}))
            out = d / "best"

            def fake_run(self, output_dir):
                Path(output_dir).mkdir(parents=True, exist_ok=True)
                (Path(output_dir) / "model.safetensors").write_bytes(b"x")

            def fake_eval(path):
                return 1.0 if "w0.7" in str(path) else 0.0

            with mock.patch("polymerge.engine.MergeEngine.run", fake_run):
                result = EvolutionOptimizer.optimize_weights_grid(
                    str(cfg), str(out), fake_eval,
                    weight_candidates=[0.3, 0.7], density_candidates=[1.0],
                )
            self.assertEqual(result["best_params"]["weight"], 0.7)
            self.assertTrue((out / "model.safetensors").exists())
            self.assertEqual([p.name for p in d.glob("*_w*_d*")], [])


class TestMoEUpcyclingMatchesDocs(unittest.TestCase):
    def _dense(self, path: Path, cfg: dict, seed: int = 0):
        torch.manual_seed(seed)
        hidden, inter = 8, 16
        tensors = {
            "model.embed_tokens.weight": torch.randn(16, hidden),
            "model.layers.0.mlp.gate_proj.weight": torch.randn(inter, hidden),
            "model.layers.0.mlp.up_proj.weight": torch.randn(inter, hidden),
            "model.layers.0.mlp.down_proj.weight": torch.randn(hidden, inter),
        }
        _write(path, tensors, cfg)

    def test_mixtral_writes_block_sparse_moe(self):
        from polymerge.moe import MoEAssembler
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            cfg = {"num_hidden_layers": 1}
            self._dense(d / "base", cfg, 1)
            self._dense(d / "e0", cfg, 2)
            self._dense(d / "e1", cfg, 3)
            MoEAssembler(str(d / "base"), [str(d / "e0"), str(d / "e1")], target_format="mixtral").assemble(str(d / "out"))
            keys = _load_all(d / "out")
            self.assertIn("model.layers.0.block_sparse_moe.gate.weight", keys)
            self.assertIn("model.layers.0.block_sparse_moe.experts.0.w1.weight", keys)
            self.assertFalse(any(".mlp.experts." in k for k in keys))

    def test_qwen_uses_top8_when_enough_experts(self):
        from polymerge.moe import MoEAssembler
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            cfg = {"num_hidden_layers": 1, "intermediate_size": 16}
            self._dense(d / "base", cfg, 1)
            experts = []
            for i in range(4):
                self._dense(d / f"e{i}", cfg, 10 + i)
                experts.append(str(d / f"e{i}"))
            assembler = MoEAssembler(str(d / "base"), experts, target_format="qwen")
            assembler.assemble(str(d / "out"))
            out_cfg = json.loads((d / "out" / "config.json").read_text())
            self.assertEqual(out_cfg["num_experts_per_tok"], 4)

    def test_gate_seed_reproducible(self):
        from polymerge.moe import MoEAssembler
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            cfg = {"num_hidden_layers": 1}
            self._dense(d / "base", cfg, 1)
            self._dense(d / "e0", cfg, 2)
            for name in ("out1", "out2"):
                MoEAssembler(str(d / "base"), [str(d / "e0")], target_format="mixtral", seed=7).assemble(str(d / name))
            g1 = _load_all(d / "out1")["model.layers.0.block_sparse_moe.gate.weight"]
            g2 = _load_all(d / "out2")["model.layers.0.block_sparse_moe.gate.weight"]
            self.assertTrue(torch.equal(g1, g2))

    def test_shared_expert_rejected_for_mixtral(self):
        from polymerge.moe import MoEAssembler
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            cfg = {"num_hidden_layers": 1}
            self._dense(d / "base", cfg)
            with self.assertRaises(ValueError):
                MoEAssembler(str(d / "base"), [str(d / "base")], target_format="mixtral",
                             shared_expert_model=str(d / "base"))


class TestGGUFWriterMemory(unittest.TestCase):
    def test_writer_spools_tensors_to_temp_file(self):
        import sys
        import types
        from polymerge.io.gguf_io import GGUFWriterWrapper

        fake_gguf = types.ModuleType("gguf")

        class FakeWriter:
            def __init__(self, path, arch, **kwargs):
                self.path = path
                self.arch = arch
                self.kwargs = kwargs

        fake_gguf.GGUFWriter = FakeWriter
        with mock.patch.dict(sys.modules, {"gguf": fake_gguf}):
            wrapper = GGUFWriterWrapper(Path("/tmp/out.gguf"), arch_name="qwen35moe")
        self.assertTrue(wrapper.writer.kwargs.get("use_temp_file"))
        self.assertEqual(wrapper.writer.arch, "qwen35moe")

    def test_out_dtype_validated(self):
        from polymerge.engine_gguf import GGUFMergeEngine
        with self.assertRaises(ValueError):
            GGUFMergeEngine(None, [], [], [], out_dtype="int8")
        engine = GGUFMergeEngine(None, [], [], [], out_dtype="float16")
        self.assertEqual(engine.out_dtype, "float16")


class TestGGUFMetadataCopy(unittest.TestCase):
    def test_copy_skips_arch_and_counts(self):
        from polymerge.io.gguf_io import GGUFWriterWrapper

        class FakeField:
            def __init__(self, value):
                self.value = value
                self.types = [None]

            def contents(self):
                return [self.value]

        class FakeSource:
            def iter_metadata(self):
                yield "general.architecture", "qwen2", "STRING", None
                yield "tokenizer.ggml.model", "gpt2", "STRING", None
                yield "split.bad", object(), "STRING", None

        class FakeWriter:
            def __init__(self):
                self.keys = []

            def add_key_value(self, key, value, value_type, sub_type=None):
                if key == "split.bad":
                    raise TypeError("unsupported")
                self.keys.append(key)

        wrapper = object.__new__(GGUFWriterWrapper)
        wrapper.writer = FakeWriter()
        copied = wrapper.copy_metadata_from(FakeSource())
        self.assertEqual(copied, 1)
        self.assertEqual(wrapper.writer.keys, ["tokenizer.ggml.model"])

    @unittest.skipUnless(importlib.util.find_spec("gguf"), "gguf not installed")
    def test_real_metadata_roundtrip(self):
        import numpy as np
        from gguf import GGUFReader, GGUFWriter
        from polymerge.io.gguf_io import GGUFReaderWrapper, GGUFWriterWrapper

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            src = d / "src.gguf"
            w = GGUFWriter(str(src), "qwen35moe")
            w.add_string("general.name", "Qwen3.6 35B")
            w.add_string("tokenizer.ggml.model", "gpt2")
            w.add_array("tokenizer.ggml.tokens", ["<a>", "<b>", "<c>"])
            w.add_uint32("qwen35moe.expert_count", 256)
            w.add_tensor("blk.0.attn_q.weight", np.arange(8, dtype=np.float32).reshape(2, 4))
            w.write_header_to_file()
            w.write_kv_data_to_file()
            w.write_tensors_to_file()
            w.close()

            reader = GGUFReaderWrapper(src)
            out = GGUFWriterWrapper(d / "out.gguf", arch_name=reader.architecture)
            out.copy_metadata_from(reader)
            out.add_tensor("blk.0.attn_q.weight", np.arange(8, dtype=np.float32).reshape(2, 4))
            out.write()

            rr = GGUFReader(str(d / "out.gguf"))
            self.assertEqual(rr.fields["general.architecture"].contents(), "qwen35moe")
            self.assertEqual(rr.fields["general.name"].contents(), "Qwen3.6 35B")
            self.assertEqual(rr.fields["tokenizer.ggml.model"].contents(), "gpt2")
            self.assertEqual(rr.fields["tokenizer.ggml.tokens"].contents(), ["<a>", "<b>", "<c>"])
            self.assertEqual(rr.fields["qwen35moe.expert_count"].contents(), 256)
            # GGUF stores dimensions in reverse order relative to numpy.
            self.assertEqual(rr.tensors[0].data.reshape(-1).tolist(), list(range(8)))


if __name__ == "__main__":
    unittest.main()


class TestQwen35TextOnly(unittest.TestCase):
    def _vlm(self, path, seed):
        torch.manual_seed(seed)
        path.mkdir(parents=True, exist_ok=True)
        save_file({
            "model.language_model.embed_tokens.weight": torch.randn(16, 8),
            "model.language_model.norm.weight": torch.randn(8),
            "model.language_model.layers.0.mlp.down_proj.weight": torch.randn(8, 8),
            "lm_head.weight": torch.randn(16, 8),
            "model.visual.blocks.0.attn.qkv.weight": torch.randn(8, 8),
            "mtp.layers.0.mlp.down_proj.weight": torch.randn(8, 8),
        }, str(path / "model.safetensors"))
        (path / "config.json").write_text(json.dumps({
            "model_type": "qwen3_5_moe",
            "architectures": ["Qwen3_5MoeForConditionalGeneration"],
            "vision_config": {"depth": 1},
            "text_config": {
                "model_type": "qwen3_5_moe_text", "hidden_size": 8,
                "num_hidden_layers": 1, "vocab_size": 16, "dtype": "bfloat16",
            },
        }))

    def test_ignore_vision_converts_to_text_only(self):
        from polymerge.config import MergeConfig
        from polymerge.engine import MergeEngine
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self._vlm(d / "a", 1)
            self._vlm(d / "b", 2)
            cfg = {"merge_method": "linear", "base_model": str(d / "a"),
                   "models": [{"model": str(d / "b")}], "dtype": "float32"}
            MergeEngine(MergeConfig.from_yaml(json.dumps(cfg))).run(str(d / "out"))
            keys = set(_load_all(d / "out"))
            self.assertIn("model.layers.0.mlp.down_proj.weight", keys)
            self.assertIn("model.embed_tokens.weight", keys)
            self.assertFalse(any(k.startswith(("model.language_model.", "model.visual.", "mtp.")) for k in keys))
            out_cfg = json.loads((d / "out" / "config.json").read_text())
            self.assertEqual(out_cfg["architectures"], ["Qwen3_5MoeForCausalLM"])
            self.assertEqual(out_cfg["model_type"], "qwen3_5_moe_text")
            self.assertNotIn("vision_config", out_cfg)
            self.assertEqual(out_cfg["num_hidden_layers"], 1)

    def test_ignore_vision_false_keeps_multimodal(self):
        from polymerge.config import MergeConfig
        from polymerge.engine import MergeEngine
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self._vlm(d / "a", 1)
            self._vlm(d / "b", 2)
            cfg = {"merge_method": "linear", "base_model": str(d / "a"),
                   "models": [{"model": str(d / "b")}], "dtype": "float32",
                   "ignore_vision": False}
            MergeEngine(MergeConfig.from_yaml(json.dumps(cfg))).run(str(d / "out"))
            keys = set(_load_all(d / "out"))
            self.assertIn("model.visual.blocks.0.attn.qkv.weight", keys)
            self.assertIn("model.language_model.layers.0.mlp.down_proj.weight", keys)
            self.assertEqual(
                json.loads((d / "out" / "config.json").read_text())["architectures"],
                ["Qwen3_5MoeForConditionalGeneration"],
            )


class TestPackedExpertPrune(unittest.TestCase):
    def test_qwen36_fused_experts_are_sliced(self):
        from polymerge.prune import ModelPruner
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            src = d / "src"
            src.mkdir()
            E, H, I = 4, 8, 4
            save_file({
                "model.language_model.layers.0.mlp.gate.weight": torch.arange(1, E + 1).unsqueeze(1) * torch.randn(E, H),
                "model.language_model.layers.0.mlp.experts.gate_up_proj": torch.randn(E, 2 * I, H),
                "model.language_model.layers.0.mlp.experts.down_proj": torch.randn(E, H, I),
                "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight": torch.randn(I, H),
                "model.language_model.layers.0.mlp.shared_expert.up_proj.weight": torch.randn(I, H),
                "model.language_model.layers.0.mlp.shared_expert.down_proj.weight": torch.randn(H, I),
                "model.language_model.layers.0.mlp.shared_expert_gate.weight": torch.randn(1, H),
            }, str(src / "model.safetensors"))
            (src / "config.json").write_text(json.dumps({
                "model_type": "qwen3_5_moe",
                "text_config": {"num_experts": E, "num_hidden_layers": 1},
            }))
            ModelPruner.prune_moe_experts(str(src), str(d / "out"), target_experts=2)
            out = _load_all(d / "out")
            self.assertEqual(tuple(out["model.language_model.layers.0.mlp.experts.gate_up_proj"].shape), (2, 2 * I, H))
            self.assertEqual(tuple(out["model.language_model.layers.0.mlp.experts.down_proj"].shape), (2, H, I))
            self.assertEqual(tuple(out["model.language_model.layers.0.mlp.gate.weight"].shape), (2, H))
            self.assertIn("model.language_model.layers.0.mlp.shared_expert_gate.weight", out)


class TestSlicerLanguageModel(unittest.TestCase):
    def test_nested_layers_sliced_and_layer_types_remapped(self):
        from polymerge.slicer import LayerSlicer
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            src = d / "src"
            src.mkdir()
            tensors = {"model.language_model.embed_tokens.weight": torch.randn(8, 8)}
            for l in range(4):
                tensors[f"model.language_model.layers.{l}.mlp.down_proj.weight"] = torch.randn(8, 8)
            tensors["mtp.layers.0.mlp.down_proj.weight"] = torch.randn(8, 8)
            save_file(tensors, str(src / "model.safetensors"))
            (src / "config.json").write_text(json.dumps({
                "num_hidden_layers": 4,
                "layer_types": ["full_attention", "linear_attention", "full_attention", "linear_attention"],
            }))
            LayerSlicer([{"sources": [{"model": str(src), "layer_range": [1, 3]}]}]).execute(str(d / "out"))
            out = _load_all(d / "out")
            self.assertIn("model.language_model.layers.0.mlp.down_proj.weight", out)
            self.assertIn("model.language_model.layers.1.mlp.down_proj.weight", out)
            self.assertNotIn("model.language_model.layers.2.mlp.down_proj.weight", out)
            self.assertIn("mtp.layers.0.mlp.down_proj.weight", out)
            cfg = json.loads((d / "out" / "config.json").read_text())
            self.assertEqual(cfg["num_hidden_layers"], 2)
            self.assertEqual(cfg["layer_types"], ["linear_attention", "full_attention"])

    def test_out_of_range_raises(self):
        from polymerge.slicer import LayerSlicer
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            src = d / "src"
            src.mkdir()
            save_file({"model.layers.0.mlp.down_proj.weight": torch.randn(8, 8)}, str(src / "model.safetensors"))
            (src / "config.json").write_text(json.dumps({"num_hidden_layers": 1}))
            with self.assertRaises(ValueError):
                LayerSlicer([{"sources": [{"model": str(src), "layer_range": [5, 7]}]}]).execute(str(d / "out"))


class TestStaleOutput(unittest.TestCase):
    def test_rerun_removes_old_index_and_shards(self):
        from polymerge.config import MergeConfig
        from polymerge.engine import MergeEngine
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            tensors = {f"model.layers.0.t{i}.weight": torch.randn(8, 8) for i in range(4)}
            for name in ("a", "b"):
                p = d / name
                p.mkdir()
                save_file(tensors, str(p / "model.safetensors"))
                (p / "config.json").write_text("{}")
            cfg = {"merge_method": "linear", "base_model": str(d / "a"),
                   "models": [{"model": str(d / "b")}], "dtype": "float32"}
            MergeEngine(MergeConfig.from_yaml(json.dumps({**cfg, "chunk_size_bytes": 1000}))).run(str(d / "out"))
            self.assertTrue((d / "out" / "model.safetensors.index.json").exists())
            MergeEngine(MergeConfig.from_yaml(json.dumps({**cfg, "chunk_size_bytes": 10 ** 9}))).run(str(d / "out"))
            files = {p.name for p in (d / "out").iterdir()}
            self.assertIn("model.safetensors", files)
            self.assertNotIn("model.safetensors.index.json", files)
            self.assertFalse(any(n.startswith("model-0000") for n in files))


class TestMoreValidation(unittest.TestCase):
    def test_out_format_rejected(self):
        from polymerge.config import MergeConfig
        with self.assertRaises(ValueError):
            MergeConfig.from_yaml(json.dumps({"out_format": "gguf"}))

    def test_quoted_weight_is_parsed(self):
        from polymerge.config import MergeConfig
        cfg = MergeConfig.from_yaml(json.dumps({"models": [{"model": "x", "weight": "0.5", "density": "0.6"}]}))
        self.assertEqual(cfg.models[0].weight, 0.5)
        self.assertEqual(cfg.models[0].density, 0.6)

    def test_bad_epsilon_and_darex(self):
        from polymerge.methods import DellaMerge, OmnimergeV2Merge
        with self.assertRaises(ValueError):
            DellaMerge().merge(torch.zeros(8), [torch.randn(8)], [1.0], [0.5], {"epsilon": 2.0})
        with self.assertRaises(ValueError):
            OmnimergeV2Merge().merge(torch.zeros(8), [torch.randn(8)], [1.0], [0.5], {"darex_q": 0.0})

    def test_mismatched_lists_rejected(self):
        from polymerge.methods import DareTiesMerge
        with self.assertRaises(ValueError):
            DareTiesMerge().merge(torch.zeros(8), [torch.randn(8), torch.randn(8)], [1.0], [0.5, 0.5], {})

    def test_truncate_vocab_larger_rejected(self):
        from polymerge.tokenizer import TokenizerTool
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            _write(d / "m", {"model.embed_tokens.weight": torch.randn(16, 8)}, {"vocab_size": 16})
            with self.assertRaises(ValueError):
                TokenizerTool.truncate_vocab(str(d / "m"), str(d / "out"), 32)

    def test_evolve_does_not_delete_non_empty_output(self):
        from polymerge.evolve import EvolutionOptimizer
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            out = d / "out"
            out.mkdir()
            (out / "keep").write_text("x")
            cfg = d / "c.yaml"
            cfg.write_text(json.dumps({"merge_method": "linear", "models": [{"model": "x"}]}))
            with self.assertRaises(FileExistsError):
                EvolutionOptimizer.optimize_weights_grid(str(cfg), str(out), lambda p: 1.0, [0.5], [1.0])


class TestLoraAndFp8Fixes(unittest.TestCase):
    def test_peft_default_adapter_keys(self):
        from polymerge.lora import LoRATool
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            base = d / "base"
            base.mkdir()
            save_file({"model.layers.0.q_proj.weight": torch.zeros(4, 4)}, str(base / "model.safetensors"))
            (base / "config.json").write_text("{}")
            ad = d / "ad"
            ad.mkdir()
            save_file({
                "base_model.model.model.layers.0.q_proj.lora_A.default.weight": torch.ones(2, 4),
                "base_model.model.model.layers.0.q_proj.lora_B.default.weight": torch.ones(4, 2),
            }, str(ad / "adapter_model.safetensors"))
            (ad / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 2}))
            LoRATool.merge_lora(str(base), str(ad), str(d / "out"))
            out = _load_all(d / "out")["model.layers.0.q_proj.weight"]
            self.assertGreater(out.abs().max().item(), 0)

    def test_merge_adapters_weight_count(self):
        from polymerge.lora import LoRATool
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            for i in range(2):
                ad = d / f"ad{i}"
                ad.mkdir()
                save_file({
                    "base_model.model.model.layers.0.q_proj.lora_A.weight": torch.ones(2, 4),
                    "base_model.model.model.layers.0.q_proj.lora_B.weight": torch.ones(4, 2),
                }, str(ad / "adapter_model.safetensors"))
                (ad / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 2}))
            with self.assertRaises(ValueError):
                LoRATool.merge_adapters([str(d / "ad0"), str(d / "ad1")], [1.0], str(d / "out"))

    def test_fp8_per_row_scale(self):
        from polymerge.config import MergeConfig
        from polymerge.engine import MergeEngine
        engine = MergeEngine(MergeConfig.from_yaml("{}"))
        w = torch.ones(4, 4, dtype=torch.float8_e4m3fn)
        scale = torch.arange(1, 5, dtype=torch.float32).reshape(4, 1)
        out = engine._dequant_fp8(w, scale)
        self.assertEqual([round(x, 2) for x in out.mean(dim=1).tolist()], [1.0, 2.0, 3.0, 4.0])

    def test_fp8_unknown_scale_raises(self):
        from polymerge.config import MergeConfig
        from polymerge.engine import MergeEngine
        engine = MergeEngine(MergeConfig.from_yaml("{}"))
        w = torch.ones(4, 4, dtype=torch.float8_e4m3fn)
        with self.assertRaises(ValueError):
            engine._dequant_fp8(w, torch.ones(3, 2))


class TestMoEFailFast(unittest.TestCase):
    def _base(self, path, cfg):
        path.mkdir(parents=True, exist_ok=True)
        save_file({
            "model.layers.0.mlp.gate_proj.weight": torch.randn(8, 8),
            "model.layers.0.mlp.up_proj.weight": torch.randn(8, 8),
            "model.layers.0.mlp.down_proj.weight": torch.randn(8, 8),
        }, str(path / "model.safetensors"))
        (path / "config.json").write_text(json.dumps(cfg))

    def test_unknown_target_format_rejected(self):
        from polymerge.moe import MoEAssembler
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self._base(d / "base", {"num_hidden_layers": 1})
            with self.assertRaises(ValueError):
                MoEAssembler(str(d / "base"), [str(d / "base")], target_format="gemm")

    def test_qwen35_upcycling_rejected(self):
        from polymerge.moe import MoEAssembler
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self._base(d / "base", {"model_type": "qwen3_5_moe", "num_hidden_layers": 1})
            with self.assertRaises(NotImplementedError):
                MoEAssembler(str(d / "base"), [str(d / "base")], target_format="qwen")

    def test_gemma_upcycling_rejected(self):
        from polymerge.moe import MoEAssembler
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self._base(d / "base", {"model_type": "gemma3", "num_hidden_layers": 1})
            with self.assertRaises(NotImplementedError):
                MoEAssembler(str(d / "base"), [str(d / "base")], target_format="gemma")


class TestDensePruneLayerTypes(unittest.TestCase):
    def test_layer_types_remapped(self):
        from polymerge.prune import ModelPruner
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            src = d / "src"
            src.mkdir()
            tensors = {"model.embed_tokens.weight": torch.randn(8, 8)}
            for l in range(4):
                for n in ("self_attn.q_proj", "self_attn.o_proj", "mlp.down_proj", "mlp.gate_proj", "mlp.up_proj"):
                    tensors[f"model.layers.{l}.{n}.weight"] = torch.randn(8, 8)
            save_file(tensors, str(src / "model.safetensors"))
            (src / "config.json").write_text(json.dumps({
                "num_hidden_layers": 4,
                "layer_types": ["full_attention", "linear_attention", "full_attention", "linear_attention"],
            }))
            ModelPruner.prune_dense_layers(str(src), str(d / "out"), drop_layers=[1])
            cfg = json.loads((d / "out" / "config.json").read_text())
            self.assertEqual(cfg["num_hidden_layers"], 3)
            self.assertEqual(cfg["layer_types"], ["full_attention", "full_attention", "linear_attention"])


class TestQwen35DensePrune(unittest.TestCase):
    def test_nested_prune_renames_and_flattens(self):
        from polymerge.prune import ModelPruner
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            src = d / "src"
            src.mkdir()
            tensors = {"model.language_model.embed_tokens.weight": torch.randn(8, 8),
                       "mtp.layers.0.mlp.down_proj.weight": torch.randn(8, 8)}
            for l in range(4):
                for n in ("self_attn.q_proj", "self_attn.o_proj", "mlp.down_proj", "mlp.gate_proj", "mlp.up_proj"):
                    tensors[f"model.language_model.layers.{l}.{n}.weight"] = torch.randn(8, 8)
            save_file(tensors, str(src / "model.safetensors"))
            (src / "config.json").write_text(json.dumps({
                "model_type": "qwen3_5_moe",
                "architectures": ["Qwen3_5MoeForConditionalGeneration"],
                "vision_config": {},
                "text_config": {"model_type": "qwen3_5_moe_text", "num_hidden_layers": 4,
                                "layer_types": ["full_attention", "linear_attention", "full_attention", "linear_attention"]},
            }))
            ModelPruner.prune_dense_layers(str(src), str(d / "out"), drop_layers=[1])
            out = _load_all(d / "out")
            self.assertIn("model.layers.0.mlp.down_proj.weight", out)
            self.assertIn("model.embed_tokens.weight", out)
            self.assertFalse(any(k.startswith(("model.language_model.", "mtp.")) for k in out))
            cfg = json.loads((d / "out" / "config.json").read_text())
            self.assertEqual(cfg["architectures"], ["Qwen3_5MoeForCausalLM"])
            self.assertEqual(cfg["num_hidden_layers"], 3)
            self.assertEqual(cfg["layer_types"], ["full_attention", "full_attention", "linear_attention"])


class TestStagedEmpty(unittest.TestCase):
    def test_staged_without_stages_raises(self):
        from polymerge.config import MergeConfig
        from polymerge.engine import MergeEngine
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            _write(d / "a", {"model.layers.0.q.weight": torch.randn(4, 4)}, {})
            cfg = MergeConfig(merge_method="linear", base_model=str(d / "a"), staged=True, stages=[])
            with self.assertRaises(ValueError):
                MergeEngine(cfg).run(str(d / "out"))


class TestOptionalHFTransfer(unittest.TestCase):
    def test_broken_hf_transfer_import_is_ignored(self):
        import builtins
        from polymerge import utils as utils_mod

        original = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "hf_transfer":
                raise RuntimeError("broken hf_transfer build")
            return original(name, *args, **kwargs)

        with mock.patch("builtins.__import__", fake_import):
            utils_mod.setup_fast_hf_transfer()  # must not raise
