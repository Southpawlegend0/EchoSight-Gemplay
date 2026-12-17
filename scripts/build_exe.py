r"""Build standalone EchoSight.exe using PyInstaller.

Usage:
    .\.venv\Scripts\python.exe scripts\build_exe.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ICON = ROOT / "assets" / "EchoSight.ico"


def main() -> int:
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--windowed",
        "--onefile",
        "--name",
        "EchoSight",
        "--paths",
        str(ROOT / "src"),
        "--collect-all",
        "dxcam",
        "--collect-all",
        "pyaudiowpatch",
        "--collect-all",
        "customtkinter",
        "--add-data",
        f"{ROOT / 'assets'};assets",
    ]
    if ICON.exists():
        cmd.extend(["--icon", str(ICON)])
    cmd.append(str(ROOT / "scripts" / "launch_hub.py"))

    print("Running:", " ".join(cmd))
    return subprocess.call(cmd, cwd=str(ROOT))


if __name__ == "__main__":
    raise SystemExit(main())
