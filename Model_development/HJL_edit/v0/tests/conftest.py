"""Use this checkout's implementation and frozen vendor during pytest."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "vendor/collaborator_v2/scripts/model"))
