"""5 Hz native 1440p DXGI visual capture (dxcam) with last-frame caching and async JPEG writer."""

from __future__ import annotations

import logging
import queue
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from echosight.config import jpeg_chroma_mode, jpeg_encode_params

logger = logging.getLogger(__name__)

_MAX_STORED_ERRORS = 50


class AsyncFrameWriter:
    """Writes BGR NumPy frames to JPEG files on a background thread without stalling capture."""

    def __init__(
        self,
        jpeg_quality: int = 90,
        max_queue_size: int = 24,
        target_size: tuple[int, int] | None = None,
    ) -> None:
        self.jpeg_quality = max(1, min(100, int(jpeg_quality)))
        self.jpeg_chroma = jpeg_chroma_mode(cv2)
        self.target_size = target_size
        self._queue: queue.Queue[tuple[Path, np.ndarray] | None] = queue.Queue(
            maxsize=max(1, int(max_queue_size))
        )
        self._stop_event = threading.Event()
        self._err_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._written = 0
        self._dropped = 0
        self._bytes_written = 0
        self._errors: list[str] = []
        self._error_count = 0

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
    def error_count(self) -> int:
        with self._err_lock:
            return self._error_count

    @property
    def errors(self) -> tuple[str, ...]:
        with self._err_lock:
            return tuple(self._errors)

    def _record_error(self, msg: str) -> None:
        with self._err_lock:
            self._error_count += 1
            if len(self._errors) < _MAX_STORED_ERRORS:
                self._errors.append(msg)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._worker, name="EchoSightFrameWriter", daemon=True
        )
        self._thread.start()

    def enqueue(self, path: Path, frame_bgr: np.ndarray) -> bool:
        if self._stop_event.is_set():
            self._dropped += 1
            return False
        try:
            self._queue.put_nowait((path, frame_bgr))
            return True
        except queue.Full:
            self._dropped += 1
            return False

    def stop(self, timeout: float = 10.0) -> None:
        if self._thread is None:
            return
        self._stop_event.set()
        try:
            self._queue.put(None, timeout=1.0)
        except queue.Full:
            logger.warning("AsyncFrameWriter queue full on stop; signaling worker via stop_event.")
        self._thread.join(timeout=timeout)
        if self._thread.is_alive():
            logger.warning("AsyncFrameWriter thread did not finish within %.1fs timeout.", timeout)
        else:
            self._thread = None

    def _worker(self) -> None:
        encode_params = jpeg_encode_params(cv2, self.jpeg_quality)
        while True:
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                if self._stop_event.is_set():
                    break
                continue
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
                # Use imencode + write_bytes so non-ASCII Windows paths work reliably
                ok, encoded = cv2.imencode(".jpg", frame, encode_params)
                if ok:
                    raw_bytes = encoded.tobytes()
                    path.write_bytes(raw_bytes)
                    self._written += 1
                    self._bytes_written += len(raw_bytes)
                else:
                    self._record_error(f"cv2.imencode returned False for {path}")
            except Exception as exc:  # pragma: no cover
                self._record_error(f"Failed writing {path}: {exc}")
            finally:
                self._queue.task_done()


class ScreenCapturer:
    """Non-blocking DXGI capture (dxcam video_mode=True) with background grabber & timestamps.

    Calls camera.get_latest_frame() on a dedicated grabber thread so the 30 Hz input loop
    never blocks waiting for DXGI vertical sync or frame updates.
    """

    def __init__(
        self,
        monitor_idx: int = 0,
        target_fps: int = 5,
        device_idx: int = 0,
        output_color: str = "BGR",
    ) -> None:
        self.device_idx = max(0, int(device_idx))
        self.monitor_idx = monitor_idx
        self.target_fps = target_fps
        self.output_color = output_color if output_color in ("BGR", "RGB") else "BGR"
        self._camera: Any | None = None
        self._cam_lock = threading.Lock()
        self._running = False
        self._stop_event = threading.Event()
        self._grab_thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._last_frame: np.ndarray | None = None
        self._last_frame_mono: float = 0.0
        self._last_grab_ok_mono: float = 0.0
        self._last_dxgi_ts: float | None = None
        self._last_frame_is_dup: bool = False
        self._frame_seq: int = 0
        self._capture_stalled: bool = False
        self._supports_timestamp: bool = True
        self._recreate_attempts: int = 0
        self._last_recreate_mono: float = 0.0

    @property
    def last_frame_is_dup(self) -> bool:
        with self._lock:
            return self._last_frame_is_dup

    @property
    def frame_seq(self) -> int:
        with self._lock:
            return self._frame_seq

    def is_capture_alive(self) -> bool:
        if not self._running or self._camera is None:
            return False
        if self._capture_stalled:
            return False
        if hasattr(self._camera, "is_capturing") and not self._camera.is_capturing:
            return False
        return True

    def last_frame_age_s(self) -> float:
        with self._lock:
            if self._last_frame_mono <= 0.0:
                return 0.0
            return max(0.0, time.perf_counter() - self._last_frame_mono)

    def last_grab_age_s(self) -> float:
        with self._lock:
            if self._last_grab_ok_mono <= 0.0:
                return 0.0
            return max(0.0, time.perf_counter() - self._last_grab_ok_mono)

    def start(self) -> None:
        if self._running:
            return
        import dxcam

        try:
            self._camera = dxcam.create(
                device_idx=self.device_idx,
                output_idx=self.monitor_idx,
                output_color=self.output_color,
            )
            if self._camera is None:
                raise RuntimeError(
                    f"Failed to initialize dxcam on device={self.device_idx}, monitor={self.monitor_idx}."
                )
            self._camera.start(target_fps=self.target_fps, video_mode=True)
            self._stop_event.clear()
            self._running = True
            self._last_frame = None
            self._last_frame_mono = 0.0
            self._last_grab_ok_mono = time.perf_counter()
            self._last_dxgi_ts = None
            self._last_frame_is_dup = False
            self._frame_seq = 0
            self._capture_stalled = False
            self._supports_timestamp = True
            self._grab_thread = threading.Thread(
                target=self._grab_loop, name="EchoSightFrameGrabber", daemon=True
            )
            self._grab_thread.start()
        except Exception:
            self.stop()
            raise

    def _grab_loop(self) -> None:
        while not self._stop_event.is_set():
            with self._cam_lock:
                cam = self._camera
            if cam is None:
                if self._stop_event.is_set():
                    break
                self._stop_event.wait(0.02)
                continue
            try:
                dxgi_ts: float | None = None
                if self._supports_timestamp:
                    try:
                        result = cam.get_latest_frame(with_timestamp=True)
                        if isinstance(result, tuple) and len(result) == 2:
                            frame, raw_ts = result
                            dxgi_ts = float(raw_ts) if raw_ts is not None else None
                        else:
                            frame = result
                    except TypeError:
                        self._supports_timestamp = False
                        frame = cam.get_latest_frame()
                else:
                    frame = cam.get_latest_frame()

                if frame is not None:
                    now = time.perf_counter()
                    with self._lock:
                        is_dup = (
                            dxgi_ts is not None
                            and self._last_dxgi_ts is not None
                            and dxgi_ts == self._last_dxgi_ts
                            and self._last_frame is not None
                        )
                        self._last_frame = frame
                        self._last_grab_ok_mono = now
                        self._capture_stalled = False
                        self._last_frame_is_dup = is_dup
                        if not is_dup:
                            self._last_frame_mono = now
                            self._frame_seq += 1
                            self._recreate_attempts = 0
                        self._last_dxgi_ts = dxgi_ts
                else:
                    if hasattr(cam, "is_capturing") and not cam.is_capturing:
                        self._capture_stalled = True
                        with self._lock:
                            self._last_frame = None
                        self._try_recreate_camera()
                    self._stop_event.wait(0.01)
            except Exception:
                if self._stop_event.is_set():
                    break
                self._stop_event.wait(0.01)

    def _try_recreate_camera(self) -> bool:
        """Attempt guarded DXGI camera recreation with exponential backoff after access loss (P1-3 / H-8)."""
        if self._stop_event.is_set():
            return False
        now = time.perf_counter()
        backoff_s = min(15.0, 1.0 * (2 ** min(self._recreate_attempts, 4)))
        if (now - self._last_recreate_mono) < backoff_s:
            return False
        self._last_recreate_mono = now
        self._recreate_attempts += 1
        new_cam: Any | None = None
        try:
            import dxcam

            with self._cam_lock:
                if self._stop_event.is_set():
                    return False
                old_cam = self._camera
                self._camera = None
            if old_cam is not None:
                try:
                    old_cam.stop()
                except Exception:
                    pass
                try:
                    old_cam.release()
                except Exception:
                    pass
            if self._stop_event.is_set():
                return False
            new_cam = dxcam.create(
                device_idx=self.device_idx,
                output_idx=self.monitor_idx,
                output_color=self.output_color,
            )
            if new_cam is None:
                return False
            if self._stop_event.is_set():
                new_cam.release()
                return False
            new_cam.start(target_fps=self.target_fps, video_mode=True)
            with self._cam_lock:
                if self._stop_event.is_set():
                    try:
                        new_cam.stop()
                    except Exception:
                        pass
                    try:
                        new_cam.release()
                    except Exception:
                        pass
                    return False
                self._camera = new_cam
                new_cam = None
            self._capture_stalled = False
            self._last_grab_ok_mono = time.perf_counter()
            logger.info("Recovered DXGI ScreenCapturer after access loss (attempt %d).", self._recreate_attempts)
            return True
        except Exception as exc:
            if new_cam is not None:
                try:
                    new_cam.stop()
                except Exception:
                    pass
                try:
                    new_cam.release()
                except Exception:
                    pass
            logger.warning("DXGI ScreenCapturer recreate attempt %d failed: %s", self._recreate_attempts, exc)
            return False

    def peek_latest_frame(self) -> tuple[np.ndarray | None, float]:
        """Return (latest_frame_bgr, monotonic_timestamp) immediately without blocking."""
        with self._lock:
            return self._last_frame, self._last_frame_mono

    def peek_latest_frame_with_dxgi(self) -> tuple[np.ndarray | None, float, float | None]:
        """Return (latest_frame_bgr, monotonic_timestamp, dxgi_timestamp_or_None)."""
        with self._lock:
            return self._last_frame, self._last_frame_mono, self._last_dxgi_ts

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
        thread_alive = False
        if self._grab_thread is not None:
            self._grab_thread.join(timeout=1.5)
            thread_alive = self._grab_thread.is_alive()
            if not thread_alive:
                self._grab_thread = None
        with self._cam_lock:
            cam = self._camera
            self._camera = None
        if cam is not None:
            try:
                if self._running:
                    try:
                        cam.stop()
                    except Exception:
                        pass
            finally:
                if not thread_alive:
                    try:
                        cam.release()
                    except Exception:
                        pass
                else:
                    logger.warning(
                        "ScreenCapturer grab thread did not exit before timeout; skipping camera.release() to avoid COM race."
                    )
        self._running = False
        with self._lock:
            self._last_frame = None
            self._last_frame_mono = 0.0
            self._last_dxgi_ts = None
