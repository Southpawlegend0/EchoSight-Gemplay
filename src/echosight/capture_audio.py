"""Selectable WASAPI loopback audio capture with Stereo 2ch fold-down, silence-gap padding,
and real-time stereo L/R RMS metering via PyAudioWPatch.
"""

from __future__ import annotations

import queue
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from echosight.config import DEFAULT_AUDIO_DEVICE


@dataclass(frozen=True)
class AudioDeviceInfo:
    index: int
    name: str
    channels: int
    sample_rate: int
    is_default: bool = False


def list_wasapi_loopback_devices() -> list[AudioDeviceInfo]:
    """Enumerate all active Windows WASAPI loopback audio devices."""
    import pyaudiowpatch as pyaudio

    pa = pyaudio.PyAudio()
    devices: list[AudioDeviceInfo] = []
    try:
        default_idx = -1
        try:
            default_dev = pa.get_default_wasapi_loopback()
            default_idx = int(default_dev["index"])
        except Exception:
            pass

        for dev in pa.get_loopback_device_info_generator():
            devices.append(
                AudioDeviceInfo(
                    index=int(dev["index"]),
                    name=str(dev["name"]),
                    channels=max(1, int(dev["maxInputChannels"])),
                    sample_rate=int(dev["defaultSampleRate"]),
                    is_default=(int(dev["index"]) == default_idx),
                )
            )
    finally:
        pa.terminate()
    return devices


def get_default_loopback_info() -> AudioDeviceInfo:
    """Inspect the default Windows WASAPI loopback device without opening a stream."""
    import pyaudiowpatch as pyaudio

    pa = pyaudio.PyAudio()
    try:
        dev = pa.get_default_wasapi_loopback()
        return AudioDeviceInfo(
            index=int(dev["index"]),
            name=str(dev["name"]),
            channels=max(1, int(dev["maxInputChannels"])),
            sample_rate=int(dev["defaultSampleRate"]),
            is_default=True,
        )
    finally:
        pa.terminate()


def resolve_loopback_device(pa: Any, preferred_name: str | None) -> AudioDeviceInfo:
    """Resolve a user-chosen loopback device name, falling back to Windows Default Output."""
    if preferred_name and preferred_name != DEFAULT_AUDIO_DEVICE:
        for dev in pa.get_loopback_device_info_generator():
            if str(dev["name"]) == preferred_name:
                return AudioDeviceInfo(
                    index=int(dev["index"]),
                    name=str(dev["name"]),
                    channels=max(1, int(dev["maxInputChannels"])),
                    sample_rate=int(dev["defaultSampleRate"]),
                )
        # Substring fallback if Windows renamed a suffix slightly
        needle = preferred_name.lower()
        for dev in pa.get_loopback_device_info_generator():
            if needle in str(dev["name"]).lower():
                return AudioDeviceInfo(
                    index=int(dev["index"]),
                    name=str(dev["name"]),
                    channels=max(1, int(dev["maxInputChannels"])),
                    sample_rate=int(dev["defaultSampleRate"]),
                )

    dev = pa.get_default_wasapi_loopback()
    return AudioDeviceInfo(
        index=int(dev["index"]),
        name=str(dev["name"]),
        channels=max(1, int(dev["maxInputChannels"])),
        sample_rate=int(dev["defaultSampleRate"]),
        is_default=True,
    )


def fold_to_stereo_int16(pcm_int16: np.ndarray, channels: int) -> np.ndarray:
    """Fold multi-channel int16 PCM (shape N x C) into clean 2-channel stereo int16 (N x 2).

    Preserves L/R directional energy balance for Phase 2 stereo tags while cutting
    8-channel virtual surround (e.g., SteelSeries Sonar) disk usage by 4x.
    """
    if pcm_int16.size == 0:
        return np.zeros((0, 2), dtype=np.int16)

    arr = pcm_int16.reshape(-1, channels)
    if channels == 2:
        return arr
    if channels == 1:
        return np.repeat(arr, 2, axis=1)

    f = arr.astype(np.float32)
    if channels >= 6:
        # Standard Windows WAVEFORMATEXTENSIBLE order: FL(0), FR(1), FC(2), LFE(3), BL(4), BR(5), [SL(6), SR(7)]
        left = f[:, 0] + 0.707 * f[:, 2] + 0.707 * f[:, 4]
        right = f[:, 1] + 0.707 * f[:, 2] + 0.707 * f[:, 5]
        norm = 1.0 + 0.707 + 0.707
        if channels >= 8:
            left = left + 0.707 * f[:, 6]
            right = right + 0.707 * f[:, 7]
            norm += 0.707
        stereo = np.stack([left / norm, right / norm], axis=1)
    else:
        left = f[:, 0::2].mean(axis=1)
        right = f[:, 1::2].mean(axis=1)
        stereo = np.stack([left, right], axis=1)

    return np.clip(np.round(stereo), -32768, 32767).astype(np.int16)


def rms_to_meter_level(rms: float, min_db: float = -55.0, max_db: float = -3.0) -> float:
    """Map linear RMS [0..1] to a perceptual logarithmic [0..1] VU meter level (like OBS/DAWs)."""
    if rms <= 1e-6:
        return 0.0
    db = 20.0 * float(np.log10(rms))
    return float(np.clip((db - min_db) / (max_db - min_db), 0.0, 1.0))
def compute_stereo_rms(stereo_int16: np.ndarray) -> tuple[float, float]:
    """Return normalized (rms_left, rms_right) in [0.0, 1.0] for VU metering."""
    if stereo_int16.size == 0:
        return 0.0, 0.0
    f = stereo_int16.astype(np.float32) / 32768.0
    if f.ndim == 1:
        val = float(np.sqrt(np.mean(f * f)))
        return min(1.0, val), min(1.0, val)
    rms_l = float(np.sqrt(np.mean(f[:, 0] * f[:, 0])))
    rms_r = float(np.sqrt(np.mean(f[:, 1] * f[:, 1]))) if f.shape[1] > 1 else rms_l
    return min(1.0, rms_l), min(1.0, rms_r)


class WasapiLoopbackRecorder:
    """Continuously writes silence-aligned WASAPI loopback PCM on a dedicated writer thread.

    PortAudio callbacks never perform blocking file I/O; raw PCM buffers are queued
    lock-free and processed by a background writer thread with a single unified silence threshold.
    """

    SILENCE_GAP_THRESHOLD_S = 0.050

    def __init__(
        self,
        output_wav_path: Path,
        device_name: str = DEFAULT_AUDIO_DEVICE,
        channel_mode: str = "stereo",
        frames_per_buffer: int = 1024,
    ) -> None:
        self.output_wav_path = Path(output_wav_path)
        self.device_name = device_name
        self.channel_mode = channel_mode if channel_mode in ("stereo", "raw") else "stereo"
        self.frames_per_buffer = frames_per_buffer

        self._pa: Any | None = None
        self._stream: Any | None = None
        self._wav: wave.Wave_write | None = None
        self._lock = threading.Lock()
        self._queue: queue.Queue[tuple[bytes, int, float] | None] = queue.Queue(maxsize=256)
        self._writer_thread: threading.Thread | None = None
        self._sample_frames_written = 0
        self._device_info: AudioDeviceInfo | None = None
        self._out_channels = 2
        self._start_mono = 0.0
        self._rms_l = 0.0
        self._rms_r = 0.0
        self._last_audio_mono = 0.0

    @property
    def device_info(self) -> AudioDeviceInfo | None:
        return self._device_info

    @property
    def sample_rate(self) -> int:
        return self._device_info.sample_rate if self._device_info else 0

    @property
    def output_channels(self) -> int:
        return self._out_channels

    def current_sample_index(self) -> int:
        with self._lock:
            return self._sample_frames_written

    def get_rms_levels(self) -> tuple[float, float, bool]:
        """Return perceptual dBFS-mapped (level_l, level_r, is_active) and decay peak hold."""
        with self._lock:
            dt_since = time.perf_counter() - self._last_audio_mono
            if dt_since >= 0.5:
                self._rms_l = 0.0
                self._rms_r = 0.0
                return 0.0, 0.0, False
            lvl_l = rms_to_meter_level(self._rms_l)
            lvl_r = rms_to_meter_level(self._rms_r)
            active = lvl_l > 0.02 or lvl_r > 0.02
            # Smooth decay between reads so short transients stay visible
            self._rms_l *= 0.65
            self._rms_r *= 0.65
            return lvl_l, lvl_r, active

    def pad_silence_to_now(self) -> int:
        """Pad silence if WASAPI paused during silent menus, using the unified 50 ms threshold."""
        with self._lock:
            if self._wav is None or self._device_info is None:
                return self._sample_frames_written
            elapsed_s = time.perf_counter() - self._start_mono
            expected_frames = int(round(elapsed_s * self._device_info.sample_rate))
            missing = expected_frames - self._sample_frames_written
            threshold = int(self._device_info.sample_rate * self.SILENCE_GAP_THRESHOLD_S)
            if missing > threshold:
                zeros = np.zeros((missing, self._out_channels), dtype=np.int16)
                self._wav.writeframes(zeros.tobytes())
                self._sample_frames_written += missing
            return self._sample_frames_written

    def start(self) -> AudioDeviceInfo:
        import pyaudiowpatch as pyaudio

        self.output_wav_path.parent.mkdir(parents=True, exist_ok=True)
        self._pa = pyaudio.PyAudio()
        info = resolve_loopback_device(self._pa, self.device_name)
        self._device_info = info
        self._out_channels = 2 if self.channel_mode == "stereo" else info.channels

        self._wav = wave.open(str(self.output_wav_path), "wb")
        self._wav.setnchannels(self._out_channels)
        self._wav.setsampwidth(2)  # paInt16
        self._wav.setframerate(info.sample_rate)
        self._start_mono = time.perf_counter()
        self._last_audio_mono = self._start_mono

        self._writer_thread = threading.Thread(
            target=self._writer_loop, args=(info,), name="EchoSightAudioWriter", daemon=True
        )
        self._writer_thread.start()

        def _callback(in_data: bytes, frame_count: int, time_info: dict, status: int):
            try:
                self._queue.put_nowait((in_data, int(frame_count), time.perf_counter()))
            except queue.Full:
                pass
            return (None, pyaudio.paContinue)

        self._stream = self._pa.open(
            format=pyaudio.paInt16,
            channels=info.channels,
            rate=info.sample_rate,
            input=True,
            input_device_index=info.index,
            frames_per_buffer=self.frames_per_buffer,
            stream_callback=_callback,
        )
        self._stream.start_stream()
        return info

    def _writer_loop(self, info: AudioDeviceInfo) -> None:
        threshold = int(info.sample_rate * self.SILENCE_GAP_THRESHOLD_S)
        while True:
            item = self._queue.get()
            if item is None:
                self._queue.task_done()
                break
            in_data, frame_count, cb_mono = item
            pcm = np.frombuffer(in_data, dtype=np.int16)
            stereo = fold_to_stereo_int16(pcm, info.channels)
            rms_l, rms_r = compute_stereo_rms(stereo)
            out_bytes = stereo.tobytes() if self.channel_mode == "stereo" else in_data

            with self._lock:
                if self._wav is not None:
                    elapsed_s = cb_mono - self._start_mono
                    expected_before = int(round(elapsed_s * info.sample_rate)) - frame_count
                    missing = expected_before - self._sample_frames_written
                    if missing > threshold:
                        zeros = np.zeros((missing, self._out_channels), dtype=np.int16)
                        self._wav.writeframes(zeros.tobytes())
                        self._sample_frames_written += missing

                    self._wav.writeframes(out_bytes)
                    self._sample_frames_written += frame_count
                    self._rms_l = max(self._rms_l * 0.85, rms_l)
                    self._rms_r = max(self._rms_r * 0.85, rms_r)
                    self._last_audio_mono = cb_mono
            self._queue.task_done()

    def stop(self) -> None:
        if self._stream is not None:
            try:
                if self._stream.is_active():
                    self._stream.stop_stream()
                self._stream.close()
            finally:
                self._stream = None

        if self._writer_thread is not None:
            try:
                self._queue.put(None, timeout=1.0)
            except queue.Full:
                pass
            self._writer_thread.join(timeout=3.0)
            self._writer_thread = None

        with self._lock:
            if self._wav is not None:
                try:
                    self._wav.close()
                finally:
                    self._wav = None

        if self._pa is not None:
            try:
                self._pa.terminate()
            finally:
                self._pa = None


class AudioLevelMonitor:
    """Lightweight non-recording WASAPI loopback listener for live VU meter previews in the Hub."""

    def __init__(self, device_name: str = DEFAULT_AUDIO_DEVICE) -> None:
        self.device_name = device_name
        self._pa: Any | None = None
        self._stream: Any | None = None
        self._lock = threading.Lock()
        self._rms_l = 0.0
        self._rms_r = 0.0
        self._last_t = 0.0

    def start(self) -> AudioDeviceInfo:
        import pyaudiowpatch as pyaudio

        self._pa = pyaudio.PyAudio()
        info = resolve_loopback_device(self._pa, self.device_name)

        def _callback(in_data: bytes, frame_count: int, time_info: dict, status: int):
            pcm = np.frombuffer(in_data, dtype=np.int16)
            stereo = fold_to_stereo_int16(pcm, info.channels)
            rms_l, rms_r = compute_stereo_rms(stereo)
            with self._lock:
                self._rms_l = max(self._rms_l * 0.85, rms_l)
                self._rms_r = max(self._rms_r * 0.85, rms_r)
                self._last_t = time.perf_counter()
            return (None, pyaudio.paContinue)

        self._stream = self._pa.open(
            format=pyaudio.paInt16,
            channels=info.channels,
            rate=info.sample_rate,
            input=True,
            input_device_index=info.index,
            frames_per_buffer=1024,
            stream_callback=_callback,
        )
        self._stream.start_stream()
        return info

    def get_levels(self) -> tuple[float, float]:
        with self._lock:
            if time.perf_counter() - self._last_t > 0.45:
                self._rms_l = 0.0
                self._rms_r = 0.0
                return 0.0, 0.0
            lvl_l = rms_to_meter_level(self._rms_l)
            lvl_r = rms_to_meter_level(self._rms_r)
            self._rms_l *= 0.65
            self._rms_r *= 0.65
            return lvl_l, lvl_r

    def stop(self) -> None:
        if self._stream is not None:
            try:
                if self._stream.is_active():
                    self._stream.stop_stream()
                self._stream.close()
            finally:
                self._stream = None
        if self._pa is not None:
            try:
                self._pa.terminate()
            finally:
                self._pa = None
