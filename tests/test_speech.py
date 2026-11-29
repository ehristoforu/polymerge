import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file, load_file

from polymerge.speech import component_of, detect_speech_profile, validate_speech_models


def _write(path: Path, tensors: dict, config: dict, preprocessor: dict = None):
    path.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path / "model.safetensors"))
    (path / "config.json").write_text(json.dumps(config))
    if preprocessor is not None:
        (path / "preprocessor_config.json").write_text(json.dumps(preprocessor))


def _load(path: Path) -> dict:
    return load_file(str(path / "model.safetensors"))


class TestSpeechProfiles(unittest.TestCase):
    def test_detect_by_config(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            _write(d / "asr", {}, {"model_type": "whisper", "architectures": ["WhisperForConditionalGeneration"]})
            _write(d / "tts", {}, {"model_type": "xtts", "architectures": ["XttsForConditionalGeneration"]})
            _write(d / "llm", {}, {"model_type": "llama"})
            self.assertEqual(detect_speech_profile(d / "asr"), "asr")
            self.assertEqual(detect_speech_profile(d / "tts"), "tts")
            self.assertEqual(detect_speech_profile(d / "llm"), "off")

    def test_detect_by_tensor_names(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            _write(d / "asr", {"model.encoder.conv1.weight": torch.randn(4), "model.decoder.embed_tokens.weight": torch.randn(4)}, {})
            self.assertEqual(detect_speech_profile(d / "asr", ["model.encoder.conv1.weight", "model.decoder.embed_tokens.weight"]), "asr")

    def test_component_of(self):
        self.assertEqual(component_of("model.encoder.layers.0.fc1.weight"), "encoder")
        self.assertEqual(component_of("model.decoder.layers.0.fc1.weight"), "decoder")
        self.assertEqual(component_of("model.language_model.layers.0.fc1.weight"), "language_model")
        self.assertEqual(component_of("vocoder.conv_pre.weight"), "vocoder")
        self.assertEqual(component_of("text_encoder.embed.weight"), "text_encoder")
        self.assertEqual(component_of("speaker_encoder.linear.weight"), "speaker")
        self.assertEqual(component_of("model.layers.0.fc1.weight"), "other")

    def test_config_mismatch_warnings(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            _write(d / "a", {}, {"n_mels": 80}, {"sampling_rate": 16000})
            _write(d / "b", {}, {"n_mels": 128}, {"sampling_rate": 22050})
            warnings = validate_speech_models(d / "a", [d / "b"])
            self.assertTrue(any("n_mels" in w for w in warnings))
            self.assertTrue(any("sampling_rate" in w for w in warnings))


class TestSpeechConfigValidation(unittest.TestCase):
    def test_bad_profile_and_component(self):
        from polymerge.config import MergeConfig
        with self.assertRaises(ValueError):
            MergeConfig.from_yaml(json.dumps({"speech_profile": "image"}))
        with self.assertRaises(ValueError):
            MergeConfig.from_yaml(json.dumps({"speech_components": ["vocoder2"]}))
        with self.assertRaises(ValueError):
            MergeConfig.from_yaml(json.dumps({"component_weights": {"vocoder2": 1.0}}))


class TestSpeechComponentMerge(unittest.TestCase):
    def _pair(self, d):
        base = {
            "model.encoder.layers.0.fc1.weight": torch.full((4, 4), 1.0),
            "model.decoder.layers.0.fc1.weight": torch.full((4, 4), 1.0),
            "model.decoder.embed_tokens.weight": torch.full((8, 4), 1.0),
        }
        source = {k: v + 2.0 for k, v in base.items()}
        _write(d / "base", base, {"model_type": "whisper", "encoder_layers": 1, "decoder_layers": 1},
               {"sampling_rate": 16000})
        _write(d / "src", source, {"model_type": "whisper", "encoder_layers": 1, "decoder_layers": 1},
               {"sampling_rate": 16000})

    def test_only_decoder_is_merged(self):
        from polymerge.config import MergeConfig
        from polymerge.engine import MergeEngine
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self._pair(d)
            cfg = {
                "merge_method": "linear", "base_model": str(d / "base"),
                "models": [{"model": str(d / "src")}], "dtype": "float32",
                "speech_profile": "asr", "speech_components": ["decoder"],
            }
            MergeEngine(MergeConfig.from_yaml(json.dumps(cfg))).run(str(d / "out"))
            out = _load(d / "out")
            self.assertTrue(torch.equal(out["model.encoder.layers.0.fc1.weight"], torch.ones(4, 4)))
            self.assertTrue(torch.equal(out["model.decoder.layers.0.fc1.weight"], torch.full((4, 4), 3.0)))
            self.assertTrue((d / "out" / "preprocessor_config.json").exists())

    def test_zero_component_weight_keeps_base(self):
        from polymerge.config import MergeConfig
        from polymerge.engine import MergeEngine
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self._pair(d)
            cfg = {
                "merge_method": "task_arithmetic", "base_model": str(d / "base"),
                "models": [{"model": str(d / "src")}], "dtype": "float32",
                "speech_profile": "asr", "component_weights": {"decoder": 0.0},
            }
            MergeEngine(MergeConfig.from_yaml(json.dumps(cfg))).run(str(d / "out"))
            out = _load(d / "out")
            self.assertTrue(torch.equal(out["model.decoder.layers.0.fc1.weight"], torch.ones(4, 4)))


class TestSpeechMoE(unittest.TestCase):
    def _model(self, path: Path, value: float, seed: int = 0):
        torch.manual_seed(seed)
        tensors = {
            "model.encoder.layers.0.fc1.weight": torch.full((8, 4), value),
            "model.encoder.layers.0.fc2.weight": torch.full((4, 8), value),
            "model.decoder.layers.0.fc1.weight": torch.full((8, 4), value),
            "model.decoder.layers.0.fc2.weight": torch.full((4, 8), value),
            "model.decoder.embed_tokens.weight": torch.randn(16, 4),
        }
        _write(path, tensors, {"model_type": "whisper", "encoder_layers": 1, "decoder_layers": 1})

    def test_upcycle_decoder_only(self):
        from polymerge.speech_moe import SpeechMoEAssembler
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self._model(d / "base", 1.0)
            self._model(d / "e0", 2.0)
            self._model(d / "e1", 3.0)
            assembler = SpeechMoEAssembler(
                str(d / "base"), [str(d / "e0"), str(d / "e1")],
                include=["decoder"], top_k=1, seed=7,
            )
            manifest = assembler.assemble(str(d / "out"))
            out = _load(d / "out")
            self.assertIn("model.encoder.layers.0.fc1.weight", out)  # untouched
            self.assertNotIn("model.decoder.layers.0.fc1.weight", out)
            self.assertEqual(tuple(out["model.decoder.layers.0.moe.gate.weight"].shape), (2, 4))
            self.assertTrue(torch.equal(
                out["model.decoder.layers.0.moe.experts.0.fc1.weight"], torch.full((8, 4), 2.0)
            ))
            self.assertTrue(torch.equal(
                out["model.decoder.layers.0.moe.experts.1.fc2.weight"], torch.full((4, 8), 3.0)
            ))
            cfg = json.loads((d / "out" / "config.json").read_text())
            self.assertEqual(cfg["num_local_experts"], 2)
            self.assertEqual(cfg["num_experts_per_tok"], 1)
            self.assertTrue(cfg["polymerge_speech_moe"]["requires_custom_modeling"])
            self.assertTrue((d / "out" / "polymerge_speech_moe.json").exists())
            self.assertEqual(len(manifest["blocks"]), 1)

    def test_discover_w1_w3_w2(self):
        from polymerge.io.safetensors_io import SafetensorsReader
        from polymerge.speech_moe import discover_ffn_blocks
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            _write(d / "m", {
                "model.decoder.layers.0.mlp.w1.weight": torch.randn(8, 4),
                "model.decoder.layers.0.mlp.w3.weight": torch.randn(8, 4),
                "model.decoder.layers.0.mlp.w2.weight": torch.randn(4, 8),
            }, {"model_type": "whisper"})
            reader = SafetensorsReader(d / "m")
            blocks = discover_ffn_blocks(reader, ["decoder"])
            reader.close()
            self.assertEqual(len(blocks), 1)
            self.assertEqual(blocks[0].projections, ("w1", "w3", "w2"))
            self.assertEqual(blocks[0].hidden_size, 4)


if __name__ == "__main__":
    unittest.main()
