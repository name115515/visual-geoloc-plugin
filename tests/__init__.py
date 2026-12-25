"""Ensure the single canonical python/ package root is importable for unittest discovery."""
import sys
from pathlib import Path

_PYTHON_ROOT = str(Path(__file__).resolve().parent.parent / "python")
if _PYTHON_ROOT not in sys.path:
    sys.path.insert(0, _PYTHON_ROOT)
