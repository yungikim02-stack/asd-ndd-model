#!/usr/bin/env python3
"""Fresh paired MAP-KG/coexpression comparison on physical GPU1."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from disease_text_views.gpu1_graph_comparison import main
if __name__ == "__main__":
    raise SystemExit(main())
