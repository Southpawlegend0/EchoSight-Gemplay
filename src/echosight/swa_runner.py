"""Persistent binary-IPC client for the isolated EchoSight C++ SWA Runner.

Drives `C:\\EchoSight\\runtime\\bin\\echosight_runner.exe` (linked against isolated
prebuilt ROCm 7 DLLs) with zero HTTP/JPEG/base64 overhead, Pinned Zone A,
true 1,024-token SWA ring buffer (`swa_full=False`), native `draft-mtp`, and
hardwired L0 empty-thought prefill.
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

DEFAULT_SWA_RUNNER_EXE = r"C:\EchoSight\runtime\bin\echosight_runner.exe"
SWA_IMAGE_TOKEN_PRESETS: tuple[int, ...] = (80, 128, 192, 266)

# Patch-aligned single-pass resize targets (48x48 effective Gemma 4 patch stride)
_TOKEN_TO_RES: dict[int, tuple[int, int]] = {
    80: (576, 288),
    128: (720, 384),
    192: (864, 480),
    266: (1056, 576),
}


def target_resolution_for_tokens(image_max_tokens: int) -> tuple[int, int]:
    """Return the patch-aligned (width, height) for single-pass INTER_AREA downscaling."""
    if image_max_tokens in _TOKEN_TO_RES:
        return _TOKEN_TO_RES[image_max_tokens]
    nearest = min(_TOKEN_TO_RES, key=lambda k: abs(k - image_max_tokens))
    return _TOKEN_TO_RES[nearest]


def prepare_frame_rgb(frame_rgb: np.ndarray, *, image_max_tokens: int = 192) -> np.ndarray:
    """Single-pass INTER_AREA resize directly to the exact patch-aligned target dimensions."""
    arr = np.asarray(frame_rgb)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB array, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    tw, th = target_resolution_for_tokens(image_max_tokens)
    h, w = arr.shape[:2]
    if w == tw and h == th:
        return np.ascontiguousarray(arr, dtype=np.uint8)
    resized = cv2.resize(arr, (tw, th), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(resized, dtype=np.uint8)


def autodetect_gemma4_ggufs() -> tuple[str, str, str]:
    """Locate cached Gemma 4 12B QAT GGUF, mmproj-BF16, and MTP drafter if present."""
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub" / "models--unsloth--gemma-4-12B-it-qat-GGUF" / "snapshots"
    if not hub_dir.exists():
        return "", "", ""
    snaps = sorted([p for p in hub_dir.iterdir() if p.is_dir()], reverse=True)
    for snap in snaps:
        model = next(snap.glob("*gemma-4-12B*Q4*gguf"), None) or next(snap.glob("*gemma-4-12B*.gguf"), None)
        mmproj = next(snap.glob("*mmproj*.gguf"), None)
        mtp = next(snap.glob("*mtp*.gguf"), None)
        if model is not None:
            return str(model), str(mmproj) if mmproj else "", str(mtp) if mtp else ""
    return "", "", ""


@dataclass(frozen=True)
class SWARunnerConfig:
    runner_exe: str = DEFAULT_SWA_RUNNER_EXE
    model_path: str = ""
    mmproj_path: str = ""
    mtp_path: str = ""
    device: str = "ROCm1"
    ctx_size: int = 16384
    image_max_tokens: int = 266
    mtp_enabled: bool = True
    mtp_n_max: int = 6
    async_mtp: bool = True
    swa_full: bool = False
    sample_temp: float = 0.0
    sample_top_p: float = 0.95
    sample_top_k: int = 40
    logits_topk1: bool = False

    def resolve_paths(self) -> tuple[str, str, str, str]:
        auto_model, auto_mmproj, auto_mtp = autodetect_gemma4_ggufs()
        exe = (self.runner_exe or DEFAULT_SWA_RUNNER_EXE).strip()
        model = (self.model_path or "").strip() or auto_model
        mmproj = (self.mmproj_path or "").strip() or auto_mmproj
        mtp = (self.mtp_path or "").strip() or auto_mtp
        return exe, model, mmproj, mtp


class EchoSightSWARunner:
    """Persistent binary-IPC client for `echosight_runner.exe`."""

    def __init__(self, cfg: SWARunnerConfig) -> None:
        self.cfg = cfg
        exe, model, mmproj, mtp = cfg.resolve_paths()
        if not Path(exe).is_file():
            raise FileNotFoundError(f"SWA runner executable not found: {exe}")
        if not model or not Path(model).is_file():
            raise FileNotFoundError(
                f"Gemma 4 12B GGUF not found ({model or 'none'}). Set Model GGUF path in GemPlay settings."
            )

        cmd = [
            exe,
            "-m",
            model,
            "--device",
            cfg.device or "ROCm1",
            "-sm",
            "none",
            "-ngl",
            "99",
            "-fa",
            "on",
            "-c",
            str(max(1024, int(cfg.ctx_size))),
            "-np",
            "1",
            "--fit",
            "off",
            "-rea",
            "off",
            "-b",
            "2048",
            "-ub",
            "1024",
            "-ctk",
            "q8_0",
            "-ctv",
            "q8_0",
            "--image-max-tokens",
            str(max(64, int(cfg.image_max_tokens))),
        ]
        if mmproj and Path(mmproj).is_file():
            cmd.extend(["--mmproj", mmproj])
        if cfg.swa_full:
            cmd.append("--swa-full")
        if cfg.mtp_enabled and mtp and Path(mtp).is_file() and cfg.mtp_n_max > 0:
            cmd.extend(
                [
                    "--spec-type",
                    "draft-mtp",
                    "-md",
                    mtp,
                    "-ngld",
                    "99",
                    "--spec-draft-n-max",
                    str(int(cfg.mtp_n_max)),
                ]
            )

        self._lock = threading.Lock()
        self._stderr_file = tempfile.NamedTemporaryFile(
            mode="wb",
            prefix="echosight_swa_runner_",
            suffix=".log",
            delete=False,
        )
        self._stderr_path = Path(self._stderr_file.name)
        env = os.environ.copy()
        if cfg.mtp_enabled and cfg.async_mtp:
            env["ECHOSIGHT_ASYNC_MTP"] = "1"
            env["LLAMA_MTP_OVERLAP_TARGET"] = "1"
        else:
            env["ECHOSIGHT_ASYNC_MTP"] = "0"
            env["LLAMA_MTP_OVERLAP_TARGET"] = "0"
        if cfg.sample_temp > 0.0:
            env["ECHOSIGHT_TEMP"] = f"{cfg.sample_temp:.3f}"
            env["ECHOSIGHT_TOP_P"] = f"{cfg.sample_top_p:.3f}"
            env["ECHOSIGHT_TOP_K"] = str(int(cfg.sample_top_k))
            env["ECHOSIGHT_LOGITS_TOPK"] = "0"
            env["LLAMA_LOGITS_TOPK"] = "0"
        else:
            env["ECHOSIGHT_TEMP"] = "0"
            if cfg.logits_topk1:
                env["ECHOSIGHT_LOGITS_TOPK"] = "1"
                env["LLAMA_LOGITS_TOPK"] = "1"
            else:
                env["ECHOSIGHT_LOGITS_TOPK"] = "0"
                env["LLAMA_LOGITS_TOPK"] = "0"
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        try:
            self.proc = subprocess.Popen(  # noqa: S603
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr_file,
                env=env,
                bufsize=0,
                creationflags=creationflags,
            )
        except Exception:
            try:
                self._stderr_file.close()
            except Exception:
                pass
            try:
                self._stderr_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise

        try:
            ready_line = self._stdout().readline().decode("utf-8", errors="replace").strip()
            if not ready_line:
                err = self._read_stderr_tail()
                raise RuntimeError(f"SWA runner failed to start:\n{err}")
            self.ready_info: dict[str, Any] = json.loads(ready_line)
            if not isinstance(self.ready_info, dict) or not self.ready_info.get("ok"):
                raise RuntimeError(f"SWA runner returned non-ok READY payload: {ready_line[:200]}")
        except Exception:
            self.close()
            raise

    def _stdin(self) -> Any:
        if self.proc.stdin is None:
            raise RuntimeError("SWA runner stdin pipe is unavailable.")
        return self.proc.stdin

    def _stdout(self) -> Any:
        if self.proc.stdout is None:
            raise RuntimeError("SWA runner stdout pipe is unavailable.")
        return self.proc.stdout

    def _read_stderr_tail(self, max_chars: int = 1200) -> str:
        try:
            self._stderr_file.flush()
            return self._stderr_path.read_text(encoding="utf-8", errors="replace")[-max_chars:]
        except OSError:
            return ""

    def _send_str(self, text: str) -> None:
        stdin = self._stdin()
        raw = text.encode("utf-8")
        stdin.write(struct.pack("<I", len(raw)))
        if raw:
            stdin.write(raw)

    def _read_json(self) -> dict[str, Any]:
        line = self._stdout().readline().decode("utf-8", errors="replace").strip()
        if not line:
            raise RuntimeError(f"SWA runner exited unexpectedly:\n{self._read_stderr_tail()}")
        return json.loads(line)

    @property
    def is_running(self) -> bool:
        proc = getattr(self, "proc", None)
        return proc is not None and proc.poll() is None

    def ping(self) -> dict[str, Any]:
        with self._lock:
            stdin = self._stdin()
            stdin.write(b"PING")
            stdin.flush()
            return self._read_json()

    def init_zone_a(self, system_prompt: str) -> dict[str, Any]:
        with self._lock:
            stdin = self._stdin()
            stdin.write(b"INIT")
            self._send_str(system_prompt)
            stdin.flush()
            return self._read_json()

    def reset_zone_b(self) -> dict[str, Any]:
        with self._lock:
            stdin = self._stdin()
            stdin.write(b"RSTB")
            stdin.flush()
            return self._read_json()

    def tick(
        self,
        images_rgb: list[np.ndarray],
        audio_f32: np.ndarray | None,
        user_text: str,
        *,
        max_tokens: int = 44,
        l0_prefill: bool = True,
        reset_first: bool = False,
        stop_str: str = "<|action_end|>",
    ) -> dict[str, Any]:
        # Validate all images and prepare zero-copy contiguous views BEFORE writing to stdin
        # so ValueError never desynchronizes the binary IPC stream.
        prepared_images: list[tuple[int, int, memoryview]] = []
        for img in images_rgb:
            arr = np.asarray(img)
            if arr.ndim != 3 or arr.shape[2] != 3:
                raise ValueError(f"Expected HxWx3 RGB array, got {arr.shape}")
            c_img = np.ascontiguousarray(arr, dtype=np.uint8)
            h, w, _ = c_img.shape
            if w <= 0 or h <= 0:
                raise ValueError(f"Expected non-empty HxWx3 RGB array, got {arr.shape}")
            prepared_images.append((w, h, memoryview(c_img).cast("B")))

        c_aud_view: memoryview | None = None
        c_aud_size = 0
        if audio_f32 is not None and audio_f32.size > 0:
            c_aud = np.ascontiguousarray(audio_f32.reshape(-1), dtype=np.float32)
            c_aud_size = int(c_aud.size)
            c_aud_view = memoryview(c_aud).cast("B")

        user_bytes = user_text.encode("utf-8")
        stop_bytes = stop_str.encode("utf-8")
        tail_buf = bytearray()
        tail_buf.extend(struct.pack("<I", len(user_bytes)))
        if user_bytes:
            tail_buf.extend(user_bytes)
        tail_buf.extend(struct.pack("<I", len(stop_bytes)))
        if stop_bytes:
            tail_buf.extend(stop_bytes)

        with self._lock:
            stdin = self._stdin()
            flags = (1 if l0_prefill else 0) | (2 if reset_first else 0)
            hdr = bytearray(b"TICK")
            hdr.extend(struct.pack("<III", flags, int(max_tokens), len(prepared_images)))
            if prepared_images:
                w0, h0, view0 = prepared_images[0]
                hdr.extend(struct.pack("<II", w0, h0))
                stdin.write(hdr)
                stdin.write(view0)
                for w, h, view in prepared_images[1:]:
                    stdin.write(struct.pack("<II", w, h))
                    stdin.write(view)
            else:
                stdin.write(hdr)
            if c_aud_view is not None:
                stdin.write(struct.pack("<I", c_aud_size))
                stdin.write(c_aud_view)
                stdin.write(tail_buf)
            else:
                stdin.write(struct.pack("<I", 0) + tail_buf)
            stdin.flush()
            return self._read_json()

    def close(self) -> None:
        proc = getattr(self, "proc", None)
        acquired = self._lock.acquire(timeout=0.3)
        try:
            if proc is not None and proc.poll() is None:
                if acquired:
                    try:
                        if proc.stdin is not None:
                            proc.stdin.write(b"QUIT")
                            proc.stdin.flush()
                        proc.wait(timeout=3.0)
                    except Exception:
                        proc.kill()
                        try:
                            proc.wait(timeout=2.0)
                        except Exception:
                            pass
                else:
                    # Another thread is blocked in readline(); force-kill directly to unblock without deadlocking.
                    try:
                        proc.kill()
                        proc.wait(timeout=2.0)
                    except Exception:
                        pass
            if proc is not None:
                for pipe in (proc.stdin, proc.stdout):
                    if pipe is not None:
                        try:
                            pipe.close()
                        except Exception:
                            pass
            try:
                self._stderr_file.close()
            except Exception:
                pass
            try:
                self._stderr_path.unlink(missing_ok=True)
            except OSError:
                pass
        finally:
            if acquired:
                self._lock.release()

    def __enter__(self) -> EchoSightSWARunner:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def run_swa_smoke_check(cfg: SWARunnerConfig) -> dict[str, Any]:
    """Start the isolated SWA runner, run 1 warmup + 1 timed stateful tick, and shut down."""
    tw, th = target_resolution_for_tokens(cfg.image_max_tokens)
    frame = np.full((th, tw, 3), (28, 34, 42), dtype=np.uint8)
    audio = np.zeros(3200, dtype=np.float32)
    sys_prompt = (
        "<|think|>\n"
        "You are EchoSight, an autonomous single-player game agent. "
        "Output: T0 <|action_start|> dX dY dZ ; k1 ; k2 ; k3 ; k4 ; k5 ; k6 <|action_end|>"
    )
    with EchoSightSWARunner(cfg) as runner:
        init_res = runner.init_zone_a(sys_prompt)
        if not init_res.get("ok"):
            raise RuntimeError(f"SWA runner INIT failed: {init_res}")
        runner.tick([frame], audio, "[T0_5m OK LOCK AUD:N L0]", max_tokens=18, l0_prefill=True)
        timed = runner.tick([frame], audio, "[T0_5m OK LOCK AUD:N L0]", max_tokens=18, l0_prefill=True)
        return {
            "ready": runner.ready_info,
            "init": init_res,
            "tick": timed,
        }
