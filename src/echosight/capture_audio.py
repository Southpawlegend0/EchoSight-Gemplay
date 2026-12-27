"""Selectable WASAPI loopback audio capture with Stereo 2ch fold-down, single-writer
silence-aligned WAV recording (with 3.5 GiB segment rollover), and lock-free VU metering.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from echosight.config import DEFAULT_AUDIO_DEVICE

logger = logging.getLogger(__name__)

_WARNED_WIDE_CHANNELS: set[int] = set()
_DEFAULT_MAX_WAV_BYTES = 3_500_000_000  # Roll over safely before 4 GiB RIFF WAV header cap
_SILENCE_PAD_CHUNK_FRAMES = 48_000      # Bounded per-write chunk (~192 KB stereo / ~768 KB 8ch)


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

    Uses headroom-safe ITU-R BS.775-inspired channel weights (normalized by total active
    weight sum so full-scale multi-channel signals never clip, trading some quiet-stereo
    headroom on 8ch virtual surround for zero hard-clipping).

    Explicit Windows WAVEFORMATEXTENSIBLE channel layouts handled:
      - 1ch (mono): duplicate to L/R
      - 2ch (stereo): passthrough
      - 3ch (2.1: FL, FR, LFE): symmetric 0.5*LFE into both L/R
      - 4ch (quad: FL, FR, BL, BR): FL+0.707*BL, FR+0.707*BR
      - 5ch (5.0: FL, FR, FC, BL, BR): FL+0.707*FC+0.707*BL, FR+0.707*FC+0.707*BR
      - 6ch (5.1: FL, FR, FC, LFE, BL, BR): drops LFE; FL+0.707*FC+0.707*BL, FR+0.707*FC+0.707*BR
      - 7ch (6.1: FL, FR, FC, LFE, BL, BR, BC): adds 0.707*BC symmetrically to L/R
      - 8ch (7.1: FL, FR, FC, LFE, BL, BR, SL, SR): adds 0.707*SL to L, 0.707*SR to R
      - >8ch: folds first 8 channels via 7.1 map and logs a one-time warning
    """
    if pcm_int16.size == 0:
        return np.zeros((0, 2), dtype=np.int16)

    if channels <= 0:
        raise ValueError(f"channels must be >= 1, got {channels}")

    arr = pcm_int16.reshape(-1, channels)
    if channels == 2:
        return arr
    if channels == 1:
        return np.repeat(arr, 2, axis=1)

    f = arr.astype(np.float32)
    c_w = 0.70710678

    if channels == 3:
        # 2.1: FL(0), FR(1), LFE(2) — keep L/R strictly symmetric
        left = f[:, 0] + 0.5 * f[:, 2]
        right = f[:, 1] + 0.5 * f[:, 2]
        norm = 1.5
    elif channels == 4:
        # Quad: FL(0), FR(1), BL(2), BR(3)
        left = f[:, 0] + c_w * f[:, 2]
        right = f[:, 1] + c_w * f[:, 3]
        norm = 1.0 + c_w
    elif channels == 5:
        # 5.0: FL(0), FR(1), FC(2), BL(3), BR(4)
        left = f[:, 0] + c_w * f[:, 2] + c_w * f[:, 3]
        right = f[:, 1] + c_w * f[:, 2] + c_w * f[:, 4]
        norm = 1.0 + 2.0 * c_w
    elif channels == 6:
        # 5.1: FL(0), FR(1), FC(2), LFE(3), BL(4), BR(5)
        left = f[:, 0] + c_w * f[:, 2] + c_w * f[:, 4]
        right = f[:, 1] + c_w * f[:, 2] + c_w * f[:, 5]
        norm = 1.0 + 2.0 * c_w
    elif channels == 7:
        # 6.1: FL(0), FR(1), FC(2), LFE(3), BL(4), BR(5), BC(6)
        left = f[:, 0] + c_w * f[:, 2] + c_w * f[:, 4] + c_w * f[:, 6]
        right = f[:, 1] + c_w * f[:, 2] + c_w * f[:, 5] + c_w * f[:, 6]
        norm = 1.0 + 3.0 * c_w
    else:
        if channels > 8 and channels not in _WARNED_WIDE_CHANNELS:
            _WARNED_WIDE_CHANNELS.add(channels)
            logger.warning(
                "Audio device reports %d channels (>8); folding first 8 channels (7.1 map) to stereo.",
                channels,
            )
        # 7.1 (or >8ch): FL(0), FR(1), FC(2), LFE(3), BL(4), BR(5), SL(6), SR(7)
        left = f[:, 0] + c_w * f[:, 2] + c_w * f[:, 4] + c_w * f[:, 6]
        right = f[:, 1] + c_w * f[:, 2] + c_w * f[:, 5] + c_w * f[:, 7]
        norm = 1.0 + 3.0 * c_w

    stereo = np.stack([left / norm, right / norm], axis=1)
    return np.clip(np.round(stereo), -32768, 32767).astype(np.int16)


_AUDIBLE_RMS_THRESHOLD = 10.0 ** (-55.0 / 20.0)


def linear_to_dbfs(value: float) -> float:
    """Convert a linear amplitude [0..1] to dBFS (clamped at -120.0 dBFS for near-zero)."""
    if value <= 1e-6:
        return -120.0
    return round(20.0 * float(np.log10(value)), 1)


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
    """Continuously writes silence-aligned WASAPI loopback PCM on a single dedicated writer thread.

    Design invariants (F-01 / F-15 / F-18):
      1. `_writer_loop()` is the SOLE writer to `self._wav` and `self._sample_frames_written`.
      2. PortAudio callbacks never perform blocking I/O or NumPy work; they only enqueue raw bytes.
      3. Silence gaps > 50 ms are padded in bounded chunks (<= 48k frames per write).
      4. Late/overlapping chunks past the hysteresis band have leading overlap trimmed so
         future audio never shifts permanently out of sync with `ticks.jsonl`.
      5. Files automatically roll over before the 4 GiB RIFF WAV limit (`_part02.wav`, ...).
    """

    SILENCE_GAP_THRESHOLD_S = 0.050
    MAX_SILENCE_PAD_S = 60.0
    _MAX_PENDING_CHUNKS = 256

    def __init__(
        self,
        output_wav_path: Path,
        device_name: str = DEFAULT_AUDIO_DEVICE,
        channel_mode: str = "stereo",
        frames_per_buffer: int = 1024,
        max_wav_bytes: int = _DEFAULT_MAX_WAV_BYTES,
        on_rollover: Callable[[], None] | None = None,
    ) -> None:
        self.output_wav_path = Path(output_wav_path)
        self.device_name = device_name
        self.channel_mode = channel_mode if channel_mode in ("stereo", "raw") else "stereo"
        self.frames_per_buffer = frames_per_buffer
        self._max_wav_bytes = max(64 * 1024, int(max_wav_bytes))
        self._on_rollover = on_rollover

        self._pa: Any | None = None
        self._stream: Any | None = None
        self._wav: wave.Wave_write | None = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._queue: queue.SimpleQueue[tuple[bytes, int, float, float | None] | None] = queue.SimpleQueue()
        self._writer_thread: threading.Thread | None = None
        self._sample_frames_written = 0
        self._silence_padded_frames = 0
        self._skipped_silence_frames = 0
        self._discontinuities: list[dict[str, Any]] = []
        self._dropped_chunks = 0
        self._clock_jump_detected = False
        self._adc_vs_qpc_drift_ms = 0.0
        self._first_adc_time: float | None = None
        self._first_cb_mono: float = 0.0
        self._segment_bytes_written = 0
        self._total_bytes_written = 0
        self._segments: list[dict[str, int | str]] = []
        self._device_info: AudioDeviceInfo | None = None
        self._out_channels = 2
        self._start_mono = 0.0
        self._rms_l = 0.0
        self._rms_r = 0.0
        self._recent_peak_lin = 0.0
        self._session_peak_lin = 0.0
        self._session_sum_sq = 0.0
        self._session_samples = 0
        self._last_audible_mono = 0.0
        self._last_audio_mono = 0.0

    @property
    def clock_jump_detected(self) -> bool:
        with self._lock:
            return self._clock_jump_detected

    @property
    def adc_vs_qpc_drift_ms(self) -> float:
        with self._lock:
            return self._adc_vs_qpc_drift_ms

    @property
    def device_info(self) -> AudioDeviceInfo | None:
        return self._device_info

    @property
    def sample_rate(self) -> int:
        return self._device_info.sample_rate if self._device_info else 0

    @property
    def output_channels(self) -> int:
        return self._out_channels

    @property
    def start_monotonic(self) -> float:
        return self._start_mono

    @property
    def dropped_chunks(self) -> int:
        return self._dropped_chunks

    @property
    def silence_padded_frames(self) -> int:
        with self._lock:
            return self._silence_padded_frames

    @property
    def skipped_silence_frames(self) -> int:
        with self._lock:
            return self._skipped_silence_frames

    @property
    def discontinuities(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(d) for d in self._discontinuities]

    @property
    def bytes_written(self) -> int:
        with self._lock:
            return self._total_bytes_written

    @property
    def segments(self) -> list[dict[str, int | str]]:
        with self._lock:
            return [dict(seg) for seg in self._segments]

    def is_stream_active(self) -> bool:
        """Return True if the underlying PortAudio WASAPI stream is still active."""
        stream = self._stream
        if stream is None:
            return False
        try:
            return bool(stream.is_active())
        except Exception:
            return False

    def current_sample_index(self) -> int:
        with self._lock:
            return self._sample_frames_written

    def expected_sample_index(self, now_mono: float | None = None) -> int:
        """Return the monotonic-clock-mapped sample frame index adjusted for capped silence skips (P1-1)."""
        if self._device_info is None or self._start_mono <= 0.0:
            return self.current_sample_index()
        t = time.perf_counter() if now_mono is None else float(now_mono)
        elapsed_s = max(0.0, t - self._start_mono)
        with self._lock:
            skipped = self._skipped_silence_frames
        return max(0, int(round(elapsed_s * self._device_info.sample_rate)) - skipped)

    def pad_silence_to_now(self, now_mono: float | None = None) -> int:
        """Return the synchronized monotonic sample index without mutating WAV state off-thread.

        Actual silence padding is owned exclusively by `_writer_loop()` (and final flush on
        `stop()`), eliminating the dual-writer audio desync race.
        """
        return self.expected_sample_index(now_mono=now_mono)

    def get_rms_levels(self) -> tuple[float, float, bool]:
        """Return perceptual dBFS-mapped (level_l, level_r, is_active) and decay peak hold."""
        with self._lock:
            dt_since = time.perf_counter() - self._last_audio_mono
            if dt_since >= 0.5:
                self._rms_l = 0.0
                self._rms_r = 0.0
                self._recent_peak_lin = 0.0
                return 0.0, 0.0, False
            lvl_l = rms_to_meter_level(self._rms_l)
            lvl_r = rms_to_meter_level(self._rms_r)
            active = lvl_l > 0.02 or lvl_r > 0.02
            # Smooth decay between reads so short transients stay visible
            self._rms_l *= 0.65
            self._rms_r *= 0.65
            self._recent_peak_lin *= 0.72
            return lvl_l, lvl_r, active

    def get_audio_health_stats(self, now_mono: float | None = None) -> dict[str, float]:
        """Return session-wide & recent dBFS telemetry for silent/low-audio capture warnings."""
        now = time.perf_counter() if now_mono is None else float(now_mono)
        with self._lock:
            session_peak = self._session_peak_lin
            session_rms = (
                float(np.sqrt(self._session_sum_sq / self._session_samples))
                if self._session_samples > 0
                else 0.0
            )
            dt_since = now - self._last_audio_mono if self._last_audio_mono > 0.0 else 999.0
            recent_peak = self._recent_peak_lin if dt_since < 0.5 else 0.0
            if self._last_audible_mono > 0.0:
                sec_since_audible = max(0.0, now - self._last_audible_mono)
            elif self._start_mono > 0.0:
                sec_since_audible = max(0.0, now - self._start_mono)
            else:
                sec_since_audible = 0.0
        return {
            "session_peak_dbfs": linear_to_dbfs(session_peak),
            "session_rms_dbfs": linear_to_dbfs(session_rms),
            "recent_peak_dbfs": linear_to_dbfs(recent_peak),
            "seconds_since_audible": round(sec_since_audible, 2),
        }

    def _open_wav_segment(self, seg_path: Path, sample_rate: int, start_frame: int) -> None:
        if self._wav is not None:
            try:
                self._wav.close()
            except Exception:
                pass
        wf = wave.open(str(seg_path), "wb")
        wf.setnchannels(self._out_channels)
        wf.setsampwidth(2)  # paInt16
        wf.setframerate(sample_rate)
        self._wav = wf
        self._segment_bytes_written = 44  # Standard WAV header overhead
        self._segments.append({"file": seg_path.name, "start_frame": int(start_frame)})

    def _next_segment_path(self) -> Path:
        part_num = len(self._segments) + 1
        stem = self.output_wav_path.stem
        suffix = self.output_wav_path.suffix or ".wav"
        return self.output_wav_path.with_name(f"{stem}_part{part_num:02d}{suffix}")

    def _write_pcm_bytes_locked(self, data: bytes, frame_count: int, sample_rate: int) -> bool:
        """Write PCM bytes on the writer thread (caller holds `self._lock`), rolling over at 3.5 GiB.

        Returns True if a segment rollover occurred (caller must invoke `self._on_rollover`
        AFTER releasing `self._lock` to avoid self-deadlock — C-1).
        """
        if self._wav is None or frame_count <= 0 or not data:
            return False
        rolled_over = False
        if (
            self._segment_bytes_written + len(data) > self._max_wav_bytes
            and self._segment_bytes_written > 44
        ):
            next_path = self._next_segment_path()
            logger.warning(
                "WAV segment reached %.2f GiB limit; rolling over to %s at frame %d.",
                self._segment_bytes_written / (1024**3),
                next_path.name,
                self._sample_frames_written,
            )
            self._open_wav_segment(next_path, sample_rate, start_frame=self._sample_frames_written)
            rolled_over = True
        self._wav.writeframes(data)
        self._segment_bytes_written += len(data)
        self._total_bytes_written += len(data)
        self._sample_frames_written += frame_count
        return rolled_over

    def _write_silence_frames_locked(self, total_frames: int, sample_rate: int) -> bool:
        """Pad `total_frames` of silence in bounded memory chunks (caller holds `self._lock`)."""
        remaining = int(total_frames)
        if remaining <= 0 or self._wav is None:
            return False
        rolled_any = False
        chunk_bytes_full: bytes | None = None
        while remaining > 0:
            n = min(remaining, _SILENCE_PAD_CHUNK_FRAMES)
            if n == _SILENCE_PAD_CHUNK_FRAMES:
                if chunk_bytes_full is None:
                    chunk_bytes_full = bytes(n * self._out_channels * 2)
                raw = chunk_bytes_full
            else:
                raw = bytes(n * self._out_channels * 2)
            if self._write_pcm_bytes_locked(raw, n, sample_rate):
                rolled_any = True
            self._silence_padded_frames += n
            remaining -= n
        return rolled_any

    def start(self) -> AudioDeviceInfo:
        import pyaudiowpatch as pyaudio

        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

        try:
            self.output_wav_path.parent.mkdir(parents=True, exist_ok=True)
            self._pa = pyaudio.PyAudio()
            info = resolve_loopback_device(self._pa, self.device_name)
            self._device_info = info
            self._out_channels = 2 if self.channel_mode == "stereo" else info.channels
            self._stop_event.clear()
            self._sample_frames_written = 0
            self._silence_padded_frames = 0
            self._skipped_silence_frames = 0
            self._discontinuities = []
            self._dropped_chunks = 0
            self._clock_jump_detected = False
            self._adc_vs_qpc_drift_ms = 0.0
            self._first_adc_time = None
            self._first_cb_mono = 0.0
            self._total_bytes_written = 0
            self._segments = []

            self._open_wav_segment(self.output_wav_path, info.sample_rate, start_frame=0)

            self._writer_thread = threading.Thread(
                target=self._writer_loop, args=(info,), name="EchoSightAudioWriter", daemon=True
            )
            self._writer_thread.start()

            def _callback(in_data: bytes, frame_count: int, time_info: dict, status: int):
                if self._queue.qsize() >= self._MAX_PENDING_CHUNKS:
                    self._dropped_chunks += 1
                    return (None, pyaudio.paContinue)
                adc_t = time_info.get("input_buffer_adc_time") if isinstance(time_info, dict) else None
                self._queue.put_nowait((in_data, int(frame_count), time.perf_counter(), adc_t))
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
            self._start_mono = time.perf_counter()
            self._last_audio_mono = self._start_mono
            self._stream.start_stream()
            return info
        except Exception:
            self.stop()
            raise

    def _process_chunk(
        self,
        info: AudioDeviceInfo,
        in_data: bytes,
        frame_count: int,
        cb_mono: float,
        threshold: int,
        adc_time: float | None = None,
    ) -> None:
        frame_bytes = max(1, info.channels * 2)
        usable_bytes = (len(in_data) // frame_bytes) * frame_bytes
        if usable_bytes <= 0:
            return
        if usable_bytes != len(in_data):
            in_data = in_data[:usable_bytes]
        frame_count = min(int(frame_count), usable_bytes // frame_bytes)
        if frame_count <= 0:
            return

        pcm = np.frombuffer(in_data, dtype=np.int16)
        stereo = fold_to_stereo_int16(pcm, info.channels)
        rms_l, rms_r = compute_stereo_rms(stereo)
        peak_lin = float(np.max(np.abs(stereo.astype(np.int32)))) / 32768.0 if stereo.size > 0 else 0.0

        rolled_over = False
        with self._lock:
            if self._wav is None:
                return
            if adc_time is not None and adc_time > 0.0:
                if self._first_adc_time is None:
                    self._first_adc_time = float(adc_time)
                    self._first_cb_mono = cb_mono
                else:
                    adc_elapsed = float(adc_time) - self._first_adc_time
                    qpc_elapsed = cb_mono - self._first_cb_mono
                    self._adc_vs_qpc_drift_ms = round((adc_elapsed - qpc_elapsed) * 1000.0, 2)

            start_anchor = self._start_mono if self._start_mono > 0.0 else cb_mono
            elapsed_s = max(0.0, cb_mono - start_anchor)
            expected_before = max(
                0,
                int(round(elapsed_s * info.sample_rate)) - self._skipped_silence_frames - frame_count,
            )
            delta = expected_before - self._sample_frames_written
            max_pad_frames = int(round(self.MAX_SILENCE_PAD_S * info.sample_rate))

            if delta > threshold:
                if delta > max_pad_frames:
                    skipped = delta - max_pad_frames
                    logger.warning(
                        "Audio clock jump detected (%.1fs gap); capping silence pad at %.0fs (skipping %d frames).",
                        delta / float(info.sample_rate),
                        self.MAX_SILENCE_PAD_S,
                        skipped,
                    )
                    self._clock_jump_detected = True
                    self._skipped_silence_frames += skipped
                    self._discontinuities.append(
                        {
                            "wav_frame": self._sample_frames_written + max_pad_frames,
                            "skipped_frames": int(skipped),
                            "gap_s": round(delta / float(info.sample_rate), 3),
                        }
                    )
                    delta = max_pad_frames
                if self._write_silence_frames_locked(delta, info.sample_rate):
                    rolled_over = True
            elif delta < -threshold:
                # Incoming packet overlaps already-written timeline beyond hysteresis: trim leading frames
                trim = min(frame_count, -delta)
                if trim >= frame_count:
                    self._rms_l = max(self._rms_l * 0.85, rms_l)
                    self._rms_r = max(self._rms_r * 0.85, rms_r)
                    self._last_audio_mono = cb_mono
                    return
                frame_count -= trim
                if self.channel_mode == "stereo":
                    stereo = stereo[trim:]
                else:
                    in_data = in_data[trim * info.channels * 2 :]

            out_bytes = stereo.tobytes() if self.channel_mode == "stereo" else in_data
            if self._write_pcm_bytes_locked(out_bytes, frame_count, info.sample_rate):
                rolled_over = True
            self._rms_l = max(self._rms_l * 0.85, rms_l)
            self._rms_r = max(self._rms_r * 0.85, rms_r)
            self._recent_peak_lin = max(self._recent_peak_lin * 0.85, peak_lin)
            self._session_peak_lin = max(self._session_peak_lin, peak_lin)
            if stereo.size > 0:
                chunk_mean_sq = 0.5 * (rms_l * rms_l + rms_r * rms_r)
                self._session_sum_sq += chunk_mean_sq * float(stereo.size)
                self._session_samples += int(stereo.size)
            if max(rms_l, rms_r) >= _AUDIBLE_RMS_THRESHOLD:
                self._last_audible_mono = cb_mono
            self._last_audio_mono = cb_mono

        # Invoke rollover callback strictly OUTSIDE self._lock to prevent self-deadlock (C-1)
        if rolled_over and self._on_rollover is not None:
            try:
                self._on_rollover()
            except Exception:
                pass

    def _writer_loop(self, info: AudioDeviceInfo) -> None:
        threshold = int(info.sample_rate * self.SILENCE_GAP_THRESHOLD_S)
        max_pad_frames = int(round(self.MAX_SILENCE_PAD_S * info.sample_rate))
        while True:
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                if self._stop_event.is_set():
                    break
                # H-5: During extended silence (>MAX_SILENCE_PAD_S), cap & record skipped frames
                # proactively so expected_sample_index() never drifts ahead into future audio.
                rolled_idle = False
                with self._lock:
                    if self._wav is not None and self._start_mono > 0.0:
                        now_expected = max(
                            0,
                            int(round(max(0.0, time.perf_counter() - self._start_mono) * info.sample_rate))
                            - self._skipped_silence_frames,
                        )
                        idle_gap = now_expected - self._sample_frames_written
                        if idle_gap > max_pad_frames:
                            skipped = idle_gap - max_pad_frames
                            self._clock_jump_detected = True
                            self._skipped_silence_frames += skipped
                            self._discontinuities.append(
                                {
                                    "wav_frame": self._sample_frames_written + max_pad_frames,
                                    "skipped_frames": int(skipped),
                                    "gap_s": round(idle_gap / float(info.sample_rate), 3),
                                }
                            )
                            rolled_idle = self._write_silence_frames_locked(max_pad_frames, info.sample_rate)
                if rolled_idle and self._on_rollover is not None:
                    try:
                        self._on_rollover()
                    except Exception:
                        pass
                continue

            if item is None:
                break

            in_data, frame_count, cb_mono, adc_time = item
            try:
                self._process_chunk(info, in_data, frame_count, cb_mono, threshold, adc_time=adc_time)
            except Exception as exc:
                logger.warning("Audio writer error: %s", exc)

        # Final trailing silence pad up to stop time so trailing silent windows stay aligned
        rolled_tail = False
        with self._lock:
            if self._wav is not None and self._start_mono > 0.0:
                stop_expected = max(
                    0,
                    int(round(max(0.0, time.perf_counter() - self._start_mono) * info.sample_rate))
                    - self._skipped_silence_frames,
                )
                trailing = stop_expected - self._sample_frames_written
                if trailing > 0:
                    if trailing > max_pad_frames:
                        skipped = trailing - max_pad_frames
                        logger.warning(
                            "Audio trailing gap %.1fs exceeded cap; capping silence pad at %.0fs (skipping %d frames).",
                            trailing / float(info.sample_rate),
                            self.MAX_SILENCE_PAD_S,
                            skipped,
                        )
                        self._clock_jump_detected = True
                        self._skipped_silence_frames += skipped
                        self._discontinuities.append(
                            {
                                "wav_frame": self._sample_frames_written + max_pad_frames,
                                "skipped_frames": int(skipped),
                                "gap_s": round(trailing / float(info.sample_rate), 3),
                            }
                        )
                        trailing = max_pad_frames
                    rolled_tail = self._write_silence_frames_locked(trailing, info.sample_rate)
        if rolled_tail and self._on_rollover is not None:
            try:
                self._on_rollover()
            except Exception:
                pass

    def stop(self) -> None:
        if self._stream is not None:
            try:
                if self._stream.is_active():
                    self._stream.stop_stream()
                self._stream.close()
            except Exception:
                pass
            finally:
                self._stream = None

        self._stop_event.set()
        if self._writer_thread is not None:
            self._queue.put_nowait(None)
            self._writer_thread.join(timeout=4.0)
            if self._writer_thread.is_alive():
                logger.warning("Audio writer thread did not finish within 4.0s timeout.")
            else:
                self._writer_thread = None

        acquired = self._lock.acquire(timeout=2.0)
        if acquired:
            try:
                if self._wav is not None:
                    try:
                        self._wav.close()
                    finally:
                        self._wav = None
            finally:
                self._lock.release()
        else:
            logger.warning("Audio lock busy during stop(); skipping WAV close to avoid hanging shutdown.")

        if self._pa is not None:
            try:
                self._pa.terminate()
            finally:
                self._pa = None


class AudioLevelMonitor:
    """Lightweight non-recording WASAPI loopback listener for live VU meter previews in the Hub.

    PortAudio callbacks only push raw PCM bytes onto a lock-free SimpleQueue (zero NumPy, zero locks),
    while a background consumer thread computes stereo fold-down and RMS metering.
    """

    def __init__(self, device_name: str = DEFAULT_AUDIO_DEVICE) -> None:
        self.device_name = device_name
        self._pa: Any | None = None
        self._stream: Any | None = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._queue: queue.SimpleQueue[bytes | None] = queue.SimpleQueue()
        self._worker: threading.Thread | None = None
        self._rms_l = 0.0
        self._rms_r = 0.0
        self._recent_peak_lin = 0.0
        self._last_t = 0.0

    def is_stream_active(self) -> bool:
        stream = self._stream
        if stream is None:
            return False
        try:
            return bool(stream.is_active())
        except Exception:
            return False

    def start(self) -> AudioDeviceInfo:
        import pyaudiowpatch as pyaudio

        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

        try:
            self._pa = pyaudio.PyAudio()
            info = resolve_loopback_device(self._pa, self.device_name)
            self._stop_event.clear()

            def _consumer() -> None:
                frame_bytes = max(1, info.channels * 2)
                while True:
                    try:
                        raw = self._queue.get(timeout=0.1)
                    except queue.Empty:
                        if self._stop_event.is_set():
                            break
                        continue
                    if raw is None:
                        break
                    # Drop stale backlog in consumer so RT callback stays lock-free
                    while self._queue.qsize() > 16:
                        try:
                            nxt = self._queue.get_nowait()
                        except queue.Empty:
                            break
                        if nxt is None:
                            return
                        raw = nxt
                    try:
                        usable = (len(raw) // frame_bytes) * frame_bytes
                        if usable <= 0:
                            continue
                        pcm = np.frombuffer(raw[:usable], dtype=np.int16)
                        stereo = fold_to_stereo_int16(pcm, info.channels)
                        rms_l, rms_r = compute_stereo_rms(stereo)
                        peak_lin = (
                            float(np.max(np.abs(stereo.astype(np.int32)))) / 32768.0
                            if stereo.size > 0
                            else 0.0
                        )
                        with self._lock:
                            self._rms_l = max(self._rms_l * 0.85, rms_l)
                            self._rms_r = max(self._rms_r * 0.85, rms_r)
                            self._recent_peak_lin = max(self._recent_peak_lin * 0.85, peak_lin)
                            self._last_t = time.perf_counter()
                    except Exception as exc:
                        logger.debug("AudioLevelMonitor consumer skipped malformed buffer: %s", exc)

            self._worker = threading.Thread(
                target=_consumer, name="EchoSightAudioMeter", daemon=True
            )
            self._worker.start()

            def _callback(in_data: bytes, frame_count: int, time_info: dict, status: int):
                self._queue.put_nowait(in_data)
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
        except Exception:
            self.stop()
            raise

    def get_levels(self) -> tuple[float, float]:
        lvl_l, lvl_r, _peak_db = self.get_levels_and_dbfs()
        return lvl_l, lvl_r

    def get_levels_and_dbfs(self) -> tuple[float, float, float]:
        with self._lock:
            if time.perf_counter() - self._last_t >= 0.5:
                self._rms_l = 0.0
                self._rms_r = 0.0
                self._recent_peak_lin = 0.0
                return 0.0, 0.0, -120.0
            lvl_l = rms_to_meter_level(self._rms_l)
            lvl_r = rms_to_meter_level(self._rms_r)
            peak_db = linear_to_dbfs(self._recent_peak_lin)
            self._rms_l *= 0.65
            self._rms_r *= 0.65
            self._recent_peak_lin *= 0.72
            return lvl_l, lvl_r, peak_db

    def stop(self) -> None:
        if self._stream is not None:
            try:
                if self._stream.is_active():
                    self._stream.stop_stream()
                self._stream.close()
            except Exception:
                pass
            finally:
                self._stream = None
        self._stop_event.set()
        if self._worker is not None:
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass
            self._worker.join(timeout=2.0)
            self._worker = None
        if self._pa is not None:
            try:
                self._pa.terminate()
            finally:
                self._pa = None



# ---------------------------------------------------------------------------
# Think-Aloud Microphone Commentary Recorder (§2.3)
# Continuous silence-padded 16 kHz mono WAV anchored to session_start_mono,
# with pre-roll ring buffer, post-roll tail, and exact 0x0000 digital silence.
# Strictly separate from audio_stereo.wav (zero game-audio bleed).
# ---------------------------------------------------------------------------


def list_input_mic_devices(pa: Any | None = None) -> list[AudioDeviceInfo]:
    """Enumerate available non-loopback Windows microphone input devices via PyAudioWPatch (H-2)."""
    devices: list[AudioDeviceInfo] = []
    seen_names: set[str] = set()
    owns_pa = pa is None
    if owns_pa:
        try:
            import pyaudiowpatch as pyaudio
        except ImportError:
            return devices
    else:
        import pyaudiowpatch as pyaudio

    try:
        if owns_pa:
            pa = pyaudio.PyAudio()
        wasapi_host_idx: int | None = None
        wasapi_default_in_idx = -1
        try:
            wasapi_info = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
            wasapi_host_idx = int(wasapi_info.get("index", -1))
            wasapi_default_in_idx = int(wasapi_info.get("defaultInputDevice", -1))
        except Exception:
            wasapi_host_idx = None

        global_default_in_idx = -1
        try:
            def_in = pa.get_default_input_device_info()
            global_default_in_idx = int(def_in.get("index", -1))
        except Exception:
            pass

        count = pa.get_device_count()
        for idx in range(count):
            try:
                info = pa.get_device_info_by_index(idx)
            except Exception:
                continue
            if info.get("isLoopbackDevice", False):
                continue
            max_in = int(info.get("maxInputChannels", 0))
            if max_in <= 0:
                continue
            host_idx = int(info.get("hostApi", -1))
            # Prefer WASAPI input devices when available to avoid duplicate MME/DirectSound entries
            if wasapi_host_idx is not None and host_idx != wasapi_host_idx:
                continue
            name = str(info.get("name", "")).strip()
            if not name or "[loopback]" in name.lower():
                continue
            if name.lower() in seen_names:
                continue
            seen_names.add(name.lower())
            default_match = (
                idx == wasapi_default_in_idx
                if (wasapi_host_idx is not None and wasapi_default_in_idx >= 0)
                else idx == global_default_in_idx
            )
            devices.append(
                AudioDeviceInfo(
                    index=idx,
                    name=name,
                    channels=min(2, max_in),
                    sample_rate=max(8000, int(round(float(info.get("defaultSampleRate", 48000))))),
                    is_default=default_match,
                )
            )

        # Fallback to any host API if WASAPI returned zero mic devices
        if not devices:
            for idx in range(count):
                try:
                    info = pa.get_device_info_by_index(idx)
                except Exception:
                    continue
                if info.get("isLoopbackDevice", False):
                    continue
                max_in = int(info.get("maxInputChannels", 0))
                if max_in <= 0:
                    continue
                name = str(info.get("name", "")).strip()
                if not name or "[loopback]" in name.lower() or name.lower() in seen_names:
                    continue
                seen_names.add(name.lower())
                devices.append(
                    AudioDeviceInfo(
                        index=idx,
                        name=name,
                        channels=min(2, max_in),
                        sample_rate=max(8000, int(round(float(info.get("defaultSampleRate", 48000))))),
                        is_default=(idx == global_default_in_idx),
                    )
                )
    except Exception as exc:
        logger.warning("Failed enumerating microphone input devices: %s", exc)
    finally:
        if owns_pa and pa is not None:
            try:
                pa.terminate()
            except Exception:
                pass

    devices.sort(key=lambda d: (not d.is_default, d.name.lower()))
    return devices


class _StatefulMonoResampler:
    """Anti-aliased, zero-drift fractional-phase mono resampler across streaming callbacks (C-5)."""

    def __init__(self, in_sr: int, out_sr: int) -> None:
        self.in_sr = max(1, int(in_sr))
        self.out_sr = max(1, int(out_sr))
        self._step = self.in_sr / float(self.out_sr)
        self._int_decim = (
            self.in_sr // self.out_sr
            if (self.in_sr > self.out_sr and self.in_sr % self.out_sr == 0)
            else 0
        )
        self._decim_offset = 0
        self._phase = 0.0
        self._tail = np.zeros(0, dtype=np.float32)
        self._kernel: np.ndarray | None = None
        if self.in_sr > self.out_sr:
            # Windowed-sinc anti-aliasing FIR low-pass filter (cutoff at 0.42 * out_sr)
            taps = max(15, int(round(21.0 * (self.in_sr / 48000.0))) | 1)
            fc = 0.42 * (self.out_sr / float(self.in_sr))
            n = np.arange(taps, dtype=np.float64) - (taps - 1) / 2.0
            k = np.sinc(2.0 * fc * n) * np.blackman(taps)
            k /= float(np.sum(k))
            self._kernel = k.astype(np.float32)
            self._fir_state = np.zeros(taps - 1, dtype=np.float32)
        else:
            self._fir_state = np.zeros(0, dtype=np.float32)

    def process(self, pcm_int16: np.ndarray, in_channels: int) -> np.ndarray:
        if pcm_int16.size == 0:
            return np.zeros(0, dtype=np.int16)
        if in_channels > 1:
            usable = (pcm_int16.size // in_channels) * in_channels
            if usable <= 0:
                return np.zeros(0, dtype=np.int16)
            mono_f = pcm_int16[:usable].reshape(-1, in_channels).astype(np.float32).mean(axis=1)
        else:
            mono_f = pcm_int16.astype(np.float32)

        if self.in_sr == self.out_sr:
            return np.clip(np.round(mono_f), -32768, 32767).astype(np.int16)

        if self._kernel is not None:
            buf = np.concatenate([self._fir_state, mono_f])
            filtered = np.convolve(buf, self._kernel, mode="valid")
            self._fir_state = buf[-(len(self._kernel) - 1) :].copy()
        else:
            filtered = mono_f

        # Fast path for exact integer decimation ratios (e.g. 48 kHz -> 16 kHz = 3:1)
        if self._int_decim > 1:
            n_filt = len(filtered)
            if n_filt <= self._decim_offset:
                self._decim_offset -= n_filt
                return np.zeros(0, dtype=np.int16)
            out_f = filtered[self._decim_offset :: self._int_decim]
            self._decim_offset = (self._decim_offset + len(out_f) * self._int_decim) - n_filt
            return np.clip(np.round(out_f), -32768, 32767).astype(np.int16)

        combined = np.concatenate([self._tail, filtered]) if self._tail.size > 0 else filtered
        n_in = len(combined)
        if n_in < 2:
            self._tail = combined.copy()
            return np.zeros(0, dtype=np.int16)

        # Generate output sample positions strictly < n_in - 1 so idx0 + 1 is always in bounds
        limit = (n_in - 1) - 1e-9
        if self._phase >= limit:
            self._tail = combined[-1:].copy()
            self._phase -= (n_in - 1)
            return np.zeros(0, dtype=np.int16)

        num_out = int(np.floor((limit - self._phase) / self._step)) + 1
        positions = self._phase + np.arange(num_out, dtype=np.float64) * self._step
        idx0 = np.floor(positions).astype(np.int64)
        idx1 = np.minimum(idx0 + 1, n_in - 1)
        frac = (positions - idx0).astype(np.float32)
        out_f = combined[idx0] * (1.0 - frac) + combined[idx1] * frac

        next_phase = self._phase + num_out * self._step
        consumed = int(np.floor(next_phase))
        consumed = min(consumed, n_in - 1)
        self._tail = combined[consumed:].copy()
        self._phase = next_phase - consumed
        return np.clip(np.round(out_f), -32768, 32767).astype(np.int16)


def _downsample_to_mono_int16(pcm_int16: np.ndarray, in_channels: int, in_sr: int, out_sr: int) -> np.ndarray:
    """Stateless convenience wrapper around _StatefulMonoResampler."""
    return _StatefulMonoResampler(in_sr, out_sr).process(pcm_int16, in_channels)


class MicThinkAloudRecorder:
    """Continuous silence-padded 16 kHz mono Think-Aloud mic recorder (§2.3).

    Guarantees:
      - Anchored to the exact same `session_start_mono` clock as `audio_stereo.wav`.
      - Writes exact `0x0000` digital zeros whenever PTT/toggle is inactive (zero room bleed).
      - Maintains a configurable pre-roll ring buffer (~300 ms) so pressing Mouse5 slightly
        late never clips the first syllable, and a post-roll tail (~250 ms) after release.
      - Emits utterance metadata for `mic_ptt_events.jsonl`.
    """

    DEFAULT_MAX_PTT_DURATION_S = 90.0

    def __init__(
        self,
        output_wav_path: Path,
        *,
        device_name: str = "",
        target_sample_rate: int = 16000,
        preroll_ms: int = 300,
        postroll_ms: int = 250,
        frames_per_buffer: int = 1024,
        max_ptt_duration_s: float = DEFAULT_MAX_PTT_DURATION_S,
    ) -> None:
        self.output_wav_path = Path(output_wav_path)
        self.device_name = device_name.strip()
        self.target_sample_rate = max(8000, int(target_sample_rate))
        self.preroll_ms = max(0, int(preroll_ms))
        self.postroll_ms = max(0, int(postroll_ms))
        self.frames_per_buffer = max(256, int(frames_per_buffer))
        self.max_ptt_duration_s = max(0.0, float(max_ptt_duration_s))

        self._preroll_samples = int(round(self.target_sample_rate * (self.preroll_ms / 1000.0)))
        self._postroll_samples = int(round(self.target_sample_rate * (self.postroll_ms / 1000.0)))

        self._pa: Any | None = None
        self._stream: Any | None = None
        self._wav: wave.Wave_write | None = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._queue: queue.SimpleQueue[tuple[bytes, int, float] | None] = queue.SimpleQueue()
        self._writer_thread: threading.Thread | None = None

        self._device_info: AudioDeviceInfo | None = None
        self._session_start_mono: float = 0.0
        self._samples_written: int = 0
        self._ptt_active: bool = False
        self._postroll_remaining: int = 0
        self._preroll_buf = np.zeros(0, dtype=np.int16)
        self._mic_rms: float = 0.0
        self._last_cb_mono: float = 0.0

        self._utterance_counter: int = 0
        self._open_utterance: dict[str, Any] | None = None
        self._completed_utterances: list[dict[str, Any]] = []
        self._auto_capped_count: int = 0
        # Pending buffered audio for pre-roll retro-fill: we hold a small delay line of size
        # `_preroll_samples` before committing to disk so that when PTT goes active, the
        # preceding `preroll_ms` of real speech is written to disk at its EXACT original sample
        # indices (zero time shift, zero clipped first syllable, exact 0x0000 zeros outside!).
        self._delay_ring: list[np.ndarray] = []
        self._delay_ring_len: int = 0

    @property
    def is_ptt_active(self) -> bool:
        with self._lock:
            return self._ptt_active

    @property
    def samples_written(self) -> int:
        with self._lock:
            return self._samples_written

    @property
    def device_info(self) -> AudioDeviceInfo | None:
        return self._device_info

    def get_mic_level(self) -> tuple[float, bool]:
        """Return (perceptual_level_0_to_1, ptt_active) strictly separate from Game Audio VU."""
        with self._lock:
            if not self._ptt_active and self._postroll_remaining <= 0:
                self._mic_rms *= 0.5
                return rms_to_meter_level(self._mic_rms), False
            lvl = rms_to_meter_level(self._mic_rms)
            self._mic_rms *= 0.7
            return lvl, self._ptt_active

    def get_utterance_events(self) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(ev) for ev in self._completed_utterances]

    def consume_auto_capped_count(self) -> int:
        """Return and clear the count of PTT utterances auto-released by max_ptt_duration_s."""
        with self._lock:
            count = self._auto_capped_count
            self._auto_capped_count = 0
            return count

    def set_ptt_active(
        self,
        active: bool,
        *,
        event_mono: float | None = None,
        window_idx: int = 0,
        frame_t: float = 0.0,
    ) -> None:
        """Update PTT/toggle gate state with exact session-clock timestamps and pre/post-roll."""
        now = time.perf_counter() if event_mono is None else float(event_mono)
        with self._lock:
            if active == self._ptt_active:
                return
            rel_t = max(0.0, now - self._session_start_mono) if self._session_start_mono > 0.0 else 0.0
            cur_timeline_sample = self._samples_written + self._delay_ring_len

            if active:
                self._ptt_active = True
                self._postroll_remaining = 0
                # Retro-enable the delay ring (up to preroll_samples) so first syllables are preserved!
                pre_start = max(0, cur_timeline_sample - self._delay_ring_len)
                self._utterance_counter += 1
                self._open_utterance = {
                    "utterance_id": self._utterance_counter,
                    "ptt_down_t": round(rel_t, 6),
                    "ptt_up_t": None,
                    "audio_start_sample": int(pre_start),
                    "audio_end_sample": int(cur_timeline_sample),
                    "anchor_window_idx": int(window_idx),
                    "anchor_frame_t": round(float(frame_t), 6),
                    "pre_roll_ms": self.preroll_ms,
                    "post_roll_ms": self.postroll_ms,
                }
                # Flush the buffered pre-roll ring immediately as live speech
                if self._delay_ring_len > 0 and self._wav is not None:
                    pre_pcm = np.concatenate(self._delay_ring) if len(self._delay_ring) > 1 else self._delay_ring[0]
                    self._wav.writeframes(pre_pcm.tobytes())
                    self._samples_written += int(pre_pcm.size)
                    self._delay_ring.clear()
                    self._delay_ring_len = 0
            else:
                self._ptt_active = False
                self._postroll_remaining = self._postroll_samples
                if self._open_utterance is not None:
                    self._open_utterance["ptt_up_t"] = round(rel_t, 6)
                    self._open_utterance["audio_end_sample"] = int(
                        self._samples_written + self._postroll_samples
                    )
                    self._completed_utterances.append(self._open_utterance)
                    self._open_utterance = None

    MAX_SILENCE_PAD_S = 60.0
    _MAX_PENDING_CHUNKS = 256

    def open_offline(self, session_start_mono: float) -> None:
        """Initialize the WAV file without opening a live PortAudio stream (for deterministic tests)."""
        self.output_wav_path.parent.mkdir(parents=True, exist_ok=True)
        wf = wave.open(str(self.output_wav_path), "wb")
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(self.target_sample_rate)
        with self._lock:
            self._wav = wf
            self._session_start_mono = float(session_start_mono)
            self._samples_written = 0
            self._ptt_active = False
            self._postroll_remaining = 0
            self._delay_ring.clear()
            self._delay_ring_len = 0
            self._completed_utterances.clear()
            self._open_utterance = None
            self._utterance_counter = 0
            self._auto_capped_count = 0

    def _write_zeros_chunked_locked(self, total_samples: int) -> None:
        """Write exact 0x0000 digital silence in bounded chunks capped at MAX_SILENCE_PAD_S (H-1)."""
        if self._wav is None or total_samples <= 0:
            return
        max_samples = int(round(self.MAX_SILENCE_PAD_S * self.target_sample_rate))
        remaining = min(int(total_samples), max_samples)
        chunk_bytes: bytes | None = None
        while remaining > 0:
            n = min(remaining, _SILENCE_PAD_CHUNK_FRAMES)
            if n == _SILENCE_PAD_CHUNK_FRAMES:
                if chunk_bytes is None:
                    chunk_bytes = bytes(n * 2)
                raw = chunk_bytes
            else:
                raw = bytes(n * 2)
            self._wav.writeframes(raw)
            self._samples_written += n
            remaining -= n

    def _process_mono_block_locked(self, mono_int16: np.ndarray, block_end_mono: float, rms: float) -> None:
        """Process one 16 kHz mono block while caller holds self._lock."""
        if self._wav is None or mono_int16.size == 0:
            return
        self._last_cb_mono = block_end_mono
        if self._ptt_active:
            if (
                self.max_ptt_duration_s > 0.0
                and self._open_utterance is not None
                and self._session_start_mono > 0.0
            ):
                rel_t = max(0.0, block_end_mono - self._session_start_mono)
                down_t = float(self._open_utterance.get("ptt_down_t", rel_t) or rel_t)
                if (rel_t - down_t) >= self.max_ptt_duration_s:
                    self._ptt_active = False
                    self._postroll_remaining = self._postroll_samples
                    self._open_utterance["ptt_up_t"] = round(rel_t, 6)
                    self._open_utterance["audio_end_sample"] = int(
                        self._samples_written + self._postroll_samples
                    )
                    self._open_utterance["auto_capped"] = True
                    self._completed_utterances.append(self._open_utterance)
                    self._open_utterance = None
                    self._auto_capped_count += 1
            if self._ptt_active:
                self._mic_rms = max(self._mic_rms * 0.85, rms)
                self._wav.writeframes(mono_int16.tobytes())
                self._samples_written += int(mono_int16.size)
                return

        if self._postroll_remaining > 0:
            take = min(int(mono_int16.size), self._postroll_remaining)
            self._mic_rms = max(self._mic_rms * 0.85, rms)
            self._wav.writeframes(mono_int16[:take].tobytes())
            self._samples_written += take
            self._postroll_remaining -= take
            rem = mono_int16[take:]
            if rem.size == 0:
                return
            mono_int16 = rem

        # Inactive: push into pre-roll delay line; anything older than preroll_samples is
        # committed to disk as EXACT 0x0000 digital zeros!
        self._delay_ring.append(mono_int16.copy())
        self._delay_ring_len += int(mono_int16.size)
        excess = self._delay_ring_len - self._preroll_samples
        if excess > 0:
            self._write_zeros_chunked_locked(excess)
            to_drop = excess
            while to_drop > 0 and self._delay_ring:
                head = self._delay_ring[0]
                if head.size <= to_drop:
                    to_drop -= int(head.size)
                    self._delay_ring.pop(0)
                else:
                    self._delay_ring[0] = head[to_drop:]
                    to_drop = 0
            self._delay_ring_len -= excess

    def process_mono_block(self, mono_int16: np.ndarray, block_end_mono: float) -> None:
        """Process one 16 kHz mono int16 block on the session timeline (handles silence gating & pre/post-roll)."""
        if mono_int16.size == 0:
            return
        rms = float(np.sqrt(np.mean((mono_int16.astype(np.float32) / 32768.0) ** 2)))
        with self._lock:
            self._process_mono_block_locked(mono_int16, block_end_mono, rms)

    def flush_and_close_offline(self, stop_mono: float | None = None) -> None:
        """Pad any remaining delay-ring / trailing timeline with exact 0x0000 zeros and close WAV."""
        end_t = time.perf_counter() if stop_mono is None else float(stop_mono)
        with self._lock:
            if self._wav is not None:
                if self._open_utterance is not None:
                    rel_t = max(0.0, end_t - self._session_start_mono) if self._session_start_mono > 0.0 else 0.0
                    self._open_utterance["ptt_up_t"] = round(rel_t, 6)
                    self._open_utterance["audio_end_sample"] = int(self._samples_written)
                    self._completed_utterances.append(self._open_utterance)
                    self._open_utterance = None
                if self._delay_ring_len > 0:
                    self._write_zeros_chunked_locked(self._delay_ring_len)
                    self._delay_ring.clear()
                    self._delay_ring_len = 0
                if self._session_start_mono > 0.0:
                    expected_total = int(round(max(0.0, end_t - self._session_start_mono) * self.target_sample_rate))
                    trailing = expected_total - self._samples_written
                    if trailing > 0:
                        self._write_zeros_chunked_locked(trailing)
                try:
                    self._wav.close()
                except Exception:
                    pass
                self._wav = None

    def start(self, session_start_mono: float) -> AudioDeviceInfo:
        """Open the selected microphone stream within one PyAudio instance (H-2)."""
        import pyaudiowpatch as pyaudio

        self._stop_event.clear()
        try:
            self._pa = pyaudio.PyAudio()
            mics = list_input_mic_devices(pa=self._pa)
            if not mics:
                raise RuntimeError("No microphone input devices found.")
            chosen: AudioDeviceInfo | None = None
            if self.device_name:
                low = self.device_name.lower()
                for m in mics:
                    if m.name.lower() == low:
                        chosen = m
                        break
                if chosen is None:
                    for m in mics:
                        if low in m.name.lower():
                            chosen = m
                            break
            if chosen is None:
                chosen = mics[0]
            self._device_info = chosen

            self.open_offline(session_start_mono=session_start_mono)
            self._writer_thread = threading.Thread(
                target=self._writer_loop, args=(chosen,), name="EchoSightMicThinkAloudWriter", daemon=True
            )
            self._writer_thread.start()

            def _cb(in_data: bytes, frame_count: int, _time_info: dict, _status: int):
                if self._queue.qsize() < self._MAX_PENDING_CHUNKS:
                    self._queue.put_nowait((in_data, int(frame_count), time.perf_counter()))
                return (None, pyaudio.paContinue)

            self._stream = self._pa.open(
                format=pyaudio.paInt16,
                channels=chosen.channels,
                rate=chosen.sample_rate,
                input=True,
                input_device_index=chosen.index,
                frames_per_buffer=self.frames_per_buffer,
                stream_callback=_cb,
            )
            self._stream.start_stream()
            return chosen
        except Exception:
            self.stop()
            raise

    def _writer_loop(self, info: AudioDeviceInfo) -> None:
        resampler = _StatefulMonoResampler(info.sample_rate, self.target_sample_rate)
        threshold = int(self.target_sample_rate * 0.1)
        while True:
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                if self._stop_event.is_set():
                    break
                continue
            if item is None:
                break
            raw_bytes, _fc, cb_mono = item
            try:
                frame_bytes = max(1, info.channels * 2)
                usable = (len(raw_bytes) // frame_bytes) * frame_bytes
                if usable <= 0:
                    continue
                pcm = np.frombuffer(raw_bytes[:usable], dtype=np.int16)
                mono_16k = resampler.process(pcm, in_channels=info.channels)
                if mono_16k.size == 0:
                    continue
                rms = float(np.sqrt(np.mean((mono_16k.astype(np.float32) / 32768.0) ** 2)))
                # Single lock acquisition across gap-check + block write (H-1) & negative-gap trim (C-5)
                with self._lock:
                    if self._wav is not None and self._session_start_mono > 0.0:
                        expected_before = max(
                            0,
                            int(round(max(0.0, cb_mono - self._session_start_mono) * self.target_sample_rate))
                            - int(mono_16k.size),
                        )
                        cur_pos = self._samples_written + self._delay_ring_len
                        gap = expected_before - cur_pos
                        if gap > threshold:
                            # Flush existing delay ring as zeros BEFORE padding gap so pre-roll never reorders (H-1)
                            if self._delay_ring_len > 0:
                                self._write_zeros_chunked_locked(self._delay_ring_len)
                                self._delay_ring.clear()
                                self._delay_ring_len = 0
                            self._write_zeros_chunked_locked(gap)
                        elif gap < -threshold:
                            trim = min(int(mono_16k.size), -gap)
                            if trim >= mono_16k.size:
                                continue
                            mono_16k = mono_16k[trim:]
                    self._process_mono_block_locked(mono_16k, cb_mono, rms)
            except Exception as exc:
                logger.warning("MicThinkAloud writer error: %s", exc)

    def stop(self, stop_mono: float | None = None) -> None:
        if self._stream is not None:
            try:
                if self._stream.is_active():
                    self._stream.stop_stream()
                self._stream.close()
            except Exception:
                pass
            finally:
                self._stream = None
        self._stop_event.set()
        if self._writer_thread is not None:
            self._queue.put_nowait(None)
            self._writer_thread.join(timeout=3.0)
            if not self._writer_thread.is_alive():
                self._writer_thread = None
        self.flush_and_close_offline(stop_mono=stop_mono)
        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception:
                pass
            finally:
                self._pa = None
