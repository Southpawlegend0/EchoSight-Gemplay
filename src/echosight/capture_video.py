"""5 Hz native 1440p DXGI visual capture (dxcam) with last-frame caching and async JPEG writer."""

from __future__ import annotations

import queue
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np


class AsyncFrameWriter:
    """Writes BGR NumPy frames to JPEG files on a background thread without stalling capture."""

    def __init__(
        self,
        jpeg_quality: int = 90,
        max_queue_size: int = 64,
        target_size: tuple[int, int] | None = None,
    ) -> None:
        self.jpeg_quality = int(jpeg_quality)
        self.target_size = target_size
        self._queue: queue.Queue[tuple[Path, np.ndarray] | None] = queue.Queue(
            maxsize=max_queue_size
        )
        self._thread: threading.Thread | None = None
        self._written = 0
        self._dropped = 0
        self._bytes_written = 0
        self._errors: list[str] = []

    @property
    def written_count(self) -> int:
        return self._written

    @property
    def dropped_count(self) -> int:
        return self._dropped

    @property
    def bytes_written(self) -> int:
        return self._bytes_written

    @property
    def errors(self) -> tuple[str, ...]:
        return tuple(self._errors)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._worker, name="LumineFrameWriter", daemon=True
        )
        self._thread.start()

    def enqueue(self, path: Path, frame_bgr: np.ndarray) -> bool:
        try:
            self._queue.put_nowait((path, frame_bgr))
            return True
        except queue.Full:
            self._dropped += 1
            return False

    def stop(self, timeout: float = 10.0) -> None:
        if self._thread is None:
            return
        self._queue.put(None)
        self._thread.join(timeout=timeout)
        self._thread = None

    def _worker(self) -> None:
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            path, frame = item
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                if self.target_size is not None:
                    tw, th = self.target_size
                    if frame.shape[1] != tw or frame.shape[0] != th:
                        frame = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
                ok = cv2.imwrite(str(path), frame, encode_params)
                if ok:
                    self._written += 1
                    try:
                        self._bytes_written += path.stat().st_size
                    except OSError:
                        pass
                else:
                    self._errors.append(f"cv2.imwrite returned False for {path}")
            except Exception as exc:  # pragma: no cover
                self._errors.append(f"Failed writing {path}: {exc}")
            finally:
                self._queue.task_done()


class ScreenCapturer:
    """Non-blocking DXGI capture (dxcam video_mode=True) with background grabber & timestamps.

    Calls camera.get_latest_frame() on a dedicated grabber thread so the 30 Hz input loop
    never blocks waiting for DXGI vertical sync or frame updates.
    """

    def __init__(self, monitor_idx: int = 0, target_fps: int = 5) -> None:
        self.monitor_idx = monitor_idx
        self.target_fps = target_fps
        self._camera: Any | None = None
        self._running = False
        self._stop_event = threading.Event()
        self._grab_thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._last_frame: np.ndarray | None = None
        self._last_frame_mono: float = 0.0

    def start(self) -> None:
        if self._running:
            return
        import dxcam

        self._camera = dxcam.create(output_idx=self.monitor_idx, output_color="BGR")
        if self._camera is None:
            raise RuntimeError(
                f"Failed to initialize dxcam on monitor index {self.monitor_idx}."
            )
        self._camera.start(target_fps=self.target_fps, video_mode=True)
        self._stop_event.clear()
        self._running = True
        self._last_frame = None
        self._last_frame_mono = 0.0
        self._grab_thread = threading.Thread(
            target=self._grab_loop, name="EchoSightFrameGrabber", daemon=True
        )
        self._grab_thread.start()

    def _grab_loop(self) -> None:
        while not self._stop_event.is_set() and self._camera is not None:
            try:
                frame = self._camera.get_latest_frame()
                if frame is not None:
                    now = time.perf_counter()
                    with self._lock:
                        self._last_frame = frame
                        self._last_frame_mono = now
            except Exception:
                if self._stop_event.is_set():
                    break
                time.sleep(0.01)

    def peek_latest_frame(self) -> tuple[np.ndarray | None, float]:
        """Return (latest_frame_bgr, monotonic_timestamp) immediately without blocking."""
        with self._lock:
            return self._last_frame, self._last_frame_mono

    def get_latest_frame(self) -> np.ndarray | None:
        """Return the latest captured frame (waits briefly on cold start for first frame)."""
        frame, _ts = self.peek_latest_frame()
        if frame is not None or not self._running:
            return frame
        deadline = time.perf_counter() + 0.5
        while time.perf_counter() < deadline:
            frame, _ts = self.peek_latest_frame()
            if frame is not None:
                return frame
            time.sleep(0.01)
        return None

    def stop(self) -> None:
        self._stop_event.set()
        if self._camera is not None:
            try:
                if self._running:
                    self._camera.stop()
            finally:
                if self._grab_thread is not None:
                    self._grab_thread.join(timeout=1.5)
                    self._grab_thread = None
                try:
                    self._camera.release()
                except Exception:
                    pass
                self._camera = None
                self._running = False
                with self._lock:
                    self._last_frame = None
                    self._last_frame_mono = 0.0
