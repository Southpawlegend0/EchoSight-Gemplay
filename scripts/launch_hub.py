"""Standalone PyInstaller entry point for LumineHub.exe."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure src/ is importable if run directly from source tree
_SRC = Path(__file__).resolve().parent.parent / "src"
if _SRC.exists() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from echosight.hub.app import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
