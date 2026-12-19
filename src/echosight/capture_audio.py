"""Selectable WASAPI loopback audio capture with Stereo 2ch fold-down, single-writer
silence-aligned WAV recording (with 3.5 GiB segment rollover), and lock-free VU metering.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
import wave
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
    ) -> None:
        self.output_wav_path = Path(output_wav_path)
        self.device_name = device_name
        self.channel_mode = channel_mode if channel_mode in ("stereo", "raw") else "stereo"
        self.frames_per_buffer = frames_per_buffer
        self._max_wav_bytes = max(64 * 1024, int(max_wav_bytes))

        self._pa: Any | None = None
        self._stream: Any | None = None
        self._wav: wave.Wave_write | None = None
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._queue: queue.SimpleQueue[tuple[bytes, int, float, float | None] | None] = queue.SimpleQueue()
        self._writer_thread: threading.Thread | None = None
        self._sample_frames_written = 0
        self._silence_padded_frames = 0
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
        """Return the monotonic-clock-mapped sample frame index on the continuous session timeline."""
        if self._device_info is None or self._start_mono <= 0.0:
            return self.current_sample_index()
        t = time.perf_counter() if now_mono is None else float(now_mono)
        elapsed_s = max(0.0, t - self._start_mono)
        return int(round(elapsed_s * self._device_info.sample_rate))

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
                return 0.0, 0.0, False
            lvl_l = rms_to_meter_level(self._rms_l)
            lvl_r = rms_to_meter_level(self._rms_r)
            active = lvl_l > 0.02 or lvl_r > 0.02
            # Smooth decay between reads so short transients stay visible
            self._rms_l *= 0.65
            self._rms_r *= 0.65
            return lvl_l, lvl_r, active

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

    def _write_pcm_bytes_locked(self, data: bytes, frame_count: int, sample_rate: int) -> None:
        """Write PCM bytes on the writer thread (caller holds `self._lock`), rolling over at 3.5 GiB."""
        if self._wav is None or frame_count <= 0 or not data:
            return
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
        self._wav.writeframes(data)
        self._segment_bytes_written += len(data)
        self._total_bytes_written += len(data)
        self._sample_frames_written += frame_count

    def _write_silence_frames_locked(self, total_frames: int, sample_rate: int) -> None:
        """Pad `total_frames` of silence in bounded memory chunks (caller holds `self._lock`)."""
        remaining = int(total_frames)
        if remaining <= 0 or self._wav is None:
            return
        chunk_bytes_full: bytes | None = None
        while remaining > 0:
            n = min(remaining, _SILENCE_PAD_CHUNK_FRAMES)
            if n == _SILENCE_PAD_CHUNK_FRAMES:
                if chunk_bytes_full is None:
                    chunk_bytes_full = bytes(n * self._out_channels * 2)
                raw = chunk_bytes_full
            else:
                raw = bytes(n * self._out_channels * 2)
            self._write_pcm_bytes_locked(raw, n, sample_rate)
            self._silence_padded_frames += n
            remaining -= n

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
            self._stream.start_stream()
            # Anchor session clock AFTER stream actually starts so WASAPI init latency doesn't pad Window 0
            self._start_mono = time.perf_counter()
            self._last_audio_mono = self._start_mono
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
            expected_before = max(0, int(round(elapsed_s * info.sample_rate)) - frame_count)
            delta = expected_before - self._sample_frames_written
            max_pad_frames = int(round(self.MAX_SILENCE_PAD_S * info.sample_rate))

            if delta > threshold:
                if delta > max_pad_frames:
                    logger.warning(
                        "Audio clock jump detected (%.1fs gap); capping silence pad at %.0fs.",
                        delta / float(info.sample_rate),
                        self.MAX_SILENCE_PAD_S,
                    )
                    self._clock_jump_detected = True
                    delta = max_pad_frames
                self._write_silence_frames_locked(delta, info.sample_rate)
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
            self._write_pcm_bytes_locked(out_bytes, frame_count, info.sample_rate)
            self._rms_l = max(self._rms_l * 0.85, rms_l)
            self._rms_r = max(self._rms_r * 0.85, rms_r)
            self._last_audio_mono = cb_mono

    def _writer_loop(self, info: AudioDeviceInfo) -> None:
        threshold = int(info.sample_rate * self.SILENCE_GAP_THRESHOLD_S)
        max_pad_frames = int(round(self.MAX_SILENCE_PAD_S * info.sample_rate))
        while True:
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                if self._stop_event.is_set():
                    break
                continue

            if item is None:
                break

            in_data, frame_count, cb_mono, adc_time = item
            try:
                self._process_chunk(info, in_data, frame_count, cb_mono, threshold, adc_time=adc_time)
            except Exception as exc:
                logger.warning("Audio writer error: %s", exc)

        # Final trailing silence pad up to stop time so trailing silent windows stay aligned
        with self._lock:
            if self._wav is not None and self._start_mono > 0.0:
                stop_expected = int(round(max(0.0, time.perf_counter() - self._start_mono) * info.sample_rate))
                trailing = stop_expected - self._sample_frames_written
                if trailing > 0:
                    if trailing > max_pad_frames:
                        logger.warning(
                            "Audio trailing gap %.1fs exceeded cap; capping silence pad at %.0fs.",
                            trailing / float(info.sample_rate),
                            self.MAX_SILENCE_PAD_S,
                        )
                        self._clock_jump_detected = True
                        trailing = max_pad_frames
                    self._write_silence_frames_locked(trailing, info.sample_rate)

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
                        with self._lock:
                            self._rms_l = max(self._rms_l * 0.85, rms_l)
                            self._rms_r = max(self._rms_r * 0.85, rms_r)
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
        with self._lock:
            if time.perf_counter() - self._last_t >= 0.5:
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
