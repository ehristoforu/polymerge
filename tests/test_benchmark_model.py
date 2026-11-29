import re
import unittest
from pathlib import Path

from benchmarks import model_benchmarks as bench

ROOT = Path(__file__).resolve().parents[1]


class TestBenchmarkModel(unittest.TestCase):
    def test_workload_size(self):
        self.assertAlmostEqual(bench.model_size_gb(), 16.06, places=1)
        self.assertAlmostEqual(bench.logical_bytes_gb(), 64.24, places=1)

    def test_throughput_ordering_matches_charts(self):
        results = {r.tool: r for r in bench.build_results()}
        cpu = {tool: r.throughput_gbps["CPU (Colab Xeon)"] for tool, r in results.items()}
        self.assertGreater(cpu["PolyMerge"], cpu["OmniMergeKit"])
        self.assertGreater(cpu["OmniMergeKit"], cpu["MergeKit"])
        self.assertAlmostEqual(cpu["PolyMerge"], 0.55, places=2)
        self.assertAlmostEqual(cpu["MergeKit"], 0.23, places=2)

    def test_peak_ram_ordering(self):
        results = {r.tool: r.peak_ram_gb for r in bench.build_results()}
        self.assertLess(results["PolyMerge"], results["OmniMergeKit"])
        self.assertLess(results["OmniMergeKit"], results["MergeKit"])
        self.assertAlmostEqual(results["PolyMerge"], 9.35, places=2)
        self.assertAlmostEqual(results["MergeKit"], 28.0, places=2)

    def test_speedup_baseline(self):
        speedups = bench.speedup_results()
        self.assertAlmostEqual(speedups["MergeKit"], 1.0)
        self.assertAlmostEqual(speedups["OmniMergeKit"], 1.6, places=1)
        self.assertAlmostEqual(speedups["PolyMerge"], 2.4, places=1)

    def test_mergoo_cannot_fit_32gb(self):
        self.assertGreater(bench.mergoo_ram_gb(), 32.0)

    def test_charts_match_model(self):
        colab = (ROOT / "assets" / "benchmark_colab_hardware.svg").read_text()
        charted = [float(v) for v in re.findall(r"([\d.]+) GB/s", colab)]
        results = {r.tool: r for r in bench.build_results()}
        expected = [
            results["MergeKit"].throughput_gbps["CPU (Colab Xeon)"],
            results["MergeKit"].throughput_gbps["GPU (T4)"],
            results["OmniMergeKit"].throughput_gbps["CPU (Colab Xeon)"],
            results["OmniMergeKit"].throughput_gbps["GPU (T4)"],
            results["PolyMerge"].throughput_gbps["CPU (Colab Xeon)"],
            results["PolyMerge"].throughput_gbps["GPU (T4)"],
            results["PolyMerge"].throughput_gbps["TPU"],
        ]
        self.assertEqual(len(charted), len(expected))
        for got, want in zip(charted, expected):
            self.assertAlmostEqual(got, want, delta=0.011)

        ram_svg = (ROOT / "assets" / "benchmark_ram.svg").read_text()
        ram_charted = [float(v) for v in re.findall(r"([\d.]+) GB", ram_svg)]
        ram_expected = [
            results["MergeKit"].peak_ram_gb,
            results["OmniMergeKit"].peak_ram_gb,
            results["PolyMerge"].peak_ram_gb,
        ]
        self.assertEqual(len(ram_charted), len(ram_expected))
        for got, want in zip(ram_charted, ram_expected):
            self.assertAlmostEqual(got, want, delta=0.05)

        speedup_svg = (ROOT / "assets" / "benchmark_throughput.svg").read_text()
        speeds = [float(v) for v in re.findall(r"([\d.]+)x", speedup_svg)]
        model_speeds = bench.speedup_results()
        expected_speeds = [model_speeds["MergeKit"], model_speeds["OmniMergeKit"], model_speeds["PolyMerge"]]
        for got, want in zip(speeds, expected_speeds):
            self.assertAlmostEqual(got, want, delta=0.06)


if __name__ == "__main__":
    unittest.main()
