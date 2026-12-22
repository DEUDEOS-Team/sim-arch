"""Testler kurulum olmadan çalışsın diye kaynak dizinlerini sys.path'e ekler."""

import sys
from pathlib import Path

ARABA_ROOT = Path(__file__).resolve().parents[1]

for _dir in (*sorted((ARABA_ROOT / "nodes").iterdir()), ARABA_ROOT / "algorithms"):
    if _dir.is_dir() and str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))
