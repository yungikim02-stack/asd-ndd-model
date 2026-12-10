#!/usr/bin/env python3
"""Three-arm main-projector ablation, fixed R2 graph and original donors."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from disease_text_views.projector_comparison import main
if __name__ == "__main__":
    raise SystemExit(main())
