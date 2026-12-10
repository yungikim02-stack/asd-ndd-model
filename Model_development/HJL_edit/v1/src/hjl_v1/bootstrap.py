"""Import the frozen collaborator v2 implementation from this project only."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
VENDOR = ROOT / "vendor/collaborator_v2/scripts/model"


def activate_vendor():
    path = str(VENDOR)
    if path not in sys.path:
        sys.path.insert(0, path)
    return VENDOR
