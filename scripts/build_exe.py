r"""Build standalone EchoSight.exe using PyInstaller (no UPX, minimal assets, CA bundle included).

Usage:
    .\.venv\Scripts\python.exe scripts\build_exe.py
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ICON = ROOT / "assets" / "EchoSight.ico"
MARK = ROOT / "assets" / "EchoSight_mark.png"


def build_pyinstaller_cmd() -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--noupx",
        "--windowed",
        "--onefile",
        "--name",
        "EchoSight",
        "--paths",
        str(ROOT / "src"),
        "--hidden-import",
        "echosight.distillation",
        "--hidden-import",
        "echosight.keys",
        "--hidden-import",
        "echosight.wav_utils",
        "--hidden-import",
        "echosight.game_profiles",
        "--collect-all",
        "dxcam",
        "--collect-all",
        "pyaudiowpatch",
        "--collect-all",
        "customtkinter",
        "--collect-all",
        "pydantic",
        "--collect-all",
        "google.genai",
        "--collect-data",
        "certifi",
    ]
    if ICON.exists():
        cmd.extend(["--icon", str(ICON)])
        cmd.extend(["--add-data", f"{ICON};assets"])
    if MARK.exists():
        cmd.extend(["--add-data", f"{MARK};assets"])
    profiles_dir = ROOT / "configs" / "game_profiles"
    if profiles_dir.exists():
        cmd.extend(["--add-data", f"{profiles_dir};configs/game_profiles"])
    cmd.append(str(ROOT / "scripts" / "launch_hub.py"))
    return cmd


def main() -> int:
    cmd = build_pyinstaller_cmd()
    print("Running:", " ".join(cmd))
    return subprocess.call(cmd, cwd=str(ROOT))


if __name__ == "__main__":
    raise SystemExit(main())
