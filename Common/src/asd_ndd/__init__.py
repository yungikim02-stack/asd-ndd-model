"""Shared analysis package with pilot-specific modules in separate folders."""
from pathlib import Path
from pkgutil import extend_path

__path__ = extend_path(__path__, __name__)
_project = Path(__file__).resolve().parents[3]
for _pilot in ("LLM_pilot", "GNN_pilot"):
    _extension = _project / _pilot / "src" / "asd_ndd"
    if _extension.is_dir() and str(_extension) not in __path__:
        __path__.append(str(_extension))
del _project, _pilot, _extension
