import sys
from pathlib import Path

# Make repo-root packages (polymerge, benchmarks) importable under the pytest CLI.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
