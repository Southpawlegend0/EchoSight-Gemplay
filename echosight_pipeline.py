#!/usr/bin/env python3
"""Standalone CLI entrypoint for the EchoSight -> Gemini distillation pipeline.

Delegates directly to ``echosight.distillation`` so the CLI and the Control Hub's
``3. Distill`` tab share a single source of truth.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.exists() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from echosight.distillation import *  # noqa: E402, F403
from echosight.distillation import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
