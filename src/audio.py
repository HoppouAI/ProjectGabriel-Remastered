import pyaudio
import numpy as np
import logging
import os
import re
import time
import warnings
warnings.filterwarnings("ignore", message="pkg_resources is deprecated", category=UserWarning)
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame

logger = logging.getLogger(__name__)

MUSIC_FADEOUT_START = 2.0  # Start fading AI voice after this many seconds
MUSIC_FADEOUT_END = 10.0   # AI voice completely muted after this many seconds


class _PitchShifter:
    """Pedalboard-based streaming pitch shifter. Batches small chunks into
    larger blocks for stable Rubber Band processing, with silence warmup
    to keep the output buffer always filled."""
    _BLOCK = 4096
    _MAX_BUF = 20480

    def __init__(self, sample_rate=24000):
        from pedalboard import Pedalboard, PitchShift
        self.sample_rate = sample_rate
        self._semitones = 0.0
        self._shift = PitchShift(semitones=0.0)
        self._board = Pedalboard([self._shift])
        self._in_pending: list[np.ndarray] = []
        self._in_len = 0
        self._out_parts: list[np.ndarray] = []
        self._out_ready = 0
        self._warmup()

    def _warmup(self):
        for _ in range(4):
            silence = np.zeros((1, self._BLOCK), dtype=np.float32)
            result = self._board(silence, self.sample_rate)
            out = result[0] * 32767.0
            if len(out) > 0:
                self._out_parts.append(out)
                self._out_ready += len(out)

    def reset(self):
        from pedalboard import Pedalboard, PitchShift
        self._shift = PitchShift(semitones=self._semitones)
        self._board = Pedalboard([self._shift])
        self._in_pending.clear()
        self._in_len = 0
        self._out_parts.clear()
        self._out_ready = 0
        self._warmup()

    def process(self, chunk: np.ndarray, semitones: float) -> np.ndarray:
        if semitones != self._semitones:
            self._semitones = semitones
            self._shift.semitones = semitones
        n = len(chunk)
        audio = chunk.astype(np.float32) / 32767.0
        self._in_pending.append(audio)
        self._in_len += len(audio)
        if self._in_len >= self._BLOCK:
            block = np.concatenate(self._in_pending)
            self._in_pending.clear()
            self._in_len = 0
            result = self._board(block.reshape(1, -1), self.sample_rate)
            processed = result[0] * 32767.0
            self._out_parts.append(processed)
            self._out_ready += len(processed)
        if self._out_ready >= n:
            combined = np.concatenate(self._out_parts)
            drain = n
            if len(combined) > self._MAX_BUF:
                extra = len(combined) - self._MAX_BUF
                drain = n + extra
                if drain > len(combined):
                    drain = len(combined)
            out = combined[:drain]
            if drain != n:
                x_old = np.linspace(0, 1, drain)
                x_new = np.linspace(0, 1, n)
                out = np.interp(x_new, x_old, out)
            leftover = combined[drain:]
            if len(leftover) > 0:
                self._out_parts = [leftover]
                self._out_ready = len(leftover)
            else:
                self._out_parts.clear()
                self._out_ready = 0
            return out
        return np.zeros(n, dtype=np.float32)


def _peak_sos(sr, f0, gain_db, q):
    a = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / sr
    al = np.sin(w0) / (2 * q)
    c = np.cos(w0)
    a0 = 1 + al / a
    return [(1 + al * a) / a0, -2 * c / a0, (1 - al * a) / a0, 1.0, -2 * c / a0, (1 - al / a) / a0]


def _high_shelf_sos(sr, f0, gain_db):
    a = 10 ** (gain_db / 40)
    w0 = 2 * np.pi * f0 / sr
    c = np.cos(w0)
    al = np.sin(w0) / 2 * np.sqrt(2)
    sa = 2 * np.sqrt(a) * al
    a0 = (a + 1) - (a - 1) * c + sa
    return [
        a * ((a + 1) + (a - 1) * c + sa) / a0,
        -2 * a * ((a - 1) + (a + 1) * c) / a0,
        a * ((a + 1) + (a - 1) * c - sa) / a0,
        1.0,
        2 * ((a - 1) - (a + 1) * c) / a0,
        ((a + 1) - (a - 1) * c - sa) / a0,
    ]


class _HissFilter:
    """Streaming peak cut plus high shelf, keeps filter state between chunks."""

    def __init__(self, sample_rate, freq, cut_db, q, shelf_freq, shelf_db):
        from scipy.signal import sosfilt_zi
        nyq = sample_rate / 2
        rows = []
        if cut_db > 0 and 0 < freq < nyq:
            rows.append(_peak_sos(sample_rate, freq, -cut_db, max(q, 0.1)))
        if shelf_db > 0 and 0 < shelf_freq < nyq:
            rows.append(_high_shelf_sos(sample_rate, shelf_freq, -shelf_db))
        self.sos = np.array(rows) if rows else None
        self.zi = sosfilt_zi(self.sos) * 0.0 if rows else None

    def process(self, samples: np.ndarray) -> np.ndarray:
        if self.sos is None or len(samples) == 0:
            return samples
        from scipy.signal import sosfilt
        out, self.zi = sosfilt(self.sos, samples, zi=self.zi)
        return out.astype(np.float32)


class _ResamplingInputStream:
    """Wraps a PyAudio input stream open at native_rate so callers can read at
    target_rate. Used when the device wont open at the rate Gemini wants
    (typically 16000 Hz), eg headsets that windows locks to 44100/48000."""

    def __init__(self, stream, native_rate, target_rate):
        self._stream = stream
        self._native_rate = native_rate
        self._target_rate = target_rate

    def read(self, num_frames, exception_on_overflow=False):
        native_frames = int(round(num_frames * self._native_rate / self._target_rate))
        data = self._stream.read(native_frames, exception_on_overflow=exception_on_overflow)
        samples = np.frombuffer(data, dtype=np.int16)
        if self._native_rate == self._target_rate or len(samples) == 0:
            return data
        new_len = max(1, int(round(len(samples) * self._target_rate / self._native_rate)))
        x_old = np.arange(len(samples))
        x_new = np.linspace(0, len(samples) - 1, new_len)
        out = np.interp(x_new, x_old, samples).astype(np.int16)
        return out.tobytes()

    def stop_stream(self):
        return self._stream.stop_stream()

    def close(self):
        return self._stream.close()

    def __getattr__(self, name):
        return getattr(self._stream, name)


class _ResamplingOutputStream:
    """Wraps a PyAudio output stream open at native_rate so callers can write
    target_rate audio. Mirror of _ResamplingInputStream for the speaker side."""

    def __init__(self, stream, native_rate, target_rate):
        self._stream = stream
        self._native_rate = native_rate
        self._target_rate = target_rate

    def write(self, data, *args, **kwargs):
        if self._native_rate == self._target_rate or not data:
            return self._stream.write(data, *args, **kwargs)
        samples = np.frombuffer(data, dtype=np.int16)
        if len(samples) == 0:
            return self._stream.write(data, *args, **kwargs)
        new_len = max(1, int(round(len(samples) * self._native_rate / self._target_rate)))
        x_old = np.arange(len(samples))
        x_new = np.linspace(0, len(samples) - 1, new_len)
        resampled = np.interp(x_new, x_old, samples).astype(np.int16).tobytes()
        return self._stream.write(resampled, *args, **kwargs)

    def stop_stream(self):
        return self._stream.stop_stream()

    def close(self):
        return self._stream.close()

    def __getattr__(self, name):
        return getattr(self._stream, name)


def _is_invalid_sample_rate_error(exc: BaseException) -> bool:
    """PortAudio reports paInvalidSampleRate as errno -9997. The OSError
    string typically contains 'Invalid sample rate'. Match either."""
    if getattr(exc, "errno", None) == -9997:
        return True
    return "Invalid sample rate" in str(exc)


class AudioManager:
    def __init__(self, config):
        self.config = config
        self.pya = pyaudio.PyAudio()
        self.boost_level = 0
        self._music_start_time = None
        self._music_paused_at = None  # Track when paused for resume
        self._current_song_name = None
        self._current_song_duration = None
        self._current_volume = 50  # Track current volume (0-300)
        self._using_boosted_sound = False  # True if using boosted Sound instead of music
        self._boosted_sound_channel = None  # Channel for boosted playback
        self._lyrics = []  # Parsed SRT entries: [(start_sec, end_sec, text), ...]
        self._pygame_ready = False
        self._thinking_sound = None  # Loaded thinking sound
        self._thinking_channel = None  # Channel playing the thinking sound
        self._pitch_semitones = 0.0
        self._pitch_shifter = None
        self._low_quality = False
        self._lq_downsample = 4      # Downsample factor (2-8)
        self._lq_bitcrush = 256.0    # Quantization step (64=harsh, 512=mild)
        self._lq_noise = 800.0       # White noise intensity (0-3000)
        self._lq_glitch = 0.03       # Glitch probability per chunk (0.0-0.2)
        self._external_music_active = False
        self._external_music_started_at: float | None = None
        self._hiss_filter = None
        self._stream = None
        self._setup_devices()

    def _get_hiss_filter(self):
        if self._hiss_filter is None:
            get = lambda key, default: self.config.get("audio", "hiss_filter", key, default=default)
            if not get("enabled", True):
                self._hiss_filter = False
            else:
                try:
                    self._hiss_filter = _HissFilter(
                        self.config.receive_sample_rate,
                        float(get("freq", 10100)),
                        float(get("cut_db", 10)),
                        float(get("q", 1.4)),
                        float(get("shelf_freq", 9000)),
                        float(get("shelf_db", 4)),
                    )
                except Exception as e:
                    logger.warning(f"Hiss filter disabled, bad settings: {e}")
                    self._hiss_filter = False
        return self._hiss_filter or None

    def _setup_devices(self):
        if self.config.input_device is not None:
            self.input_device = self.config.input_device
        else:
            self.input_device = self.pya.get_default_input_device_info()["index"]
        if self.config.output_device is not None:
            self.output_device = self.config.output_device
        else:
            self.output_device = self.pya.get_default_output_device_info()["index"]

    def _setup_pygame(self):
        if self._pygame_ready:
            return
        pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=2048)
        self._pygame_ready = True

    def open_input_stream(self):
        target_rate = self.config.send_sample_rate
        try:
            return self.pya.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=target_rate,
                input=True,
                input_device_index=self.input_device,
                frames_per_buffer=self.config.chunk_size,
            )
        except OSError as e:
            if not _is_invalid_sample_rate_error(e):
                raise
            try:
                info = self.pya.get_device_info_by_index(self.input_device)
                native_rate = int(info.get("defaultSampleRate", 48000))
                dev_name = info.get("name", f"#{self.input_device}")
            except Exception:
                native_rate = 48000
                dev_name = f"#{self.input_device}"
            if native_rate == target_rate:
                native_rate = 48000
            native_chunk = int(round(self.config.chunk_size * native_rate / target_rate))
            logger.warning(
                f"Mic '{dev_name}' wont open at {target_rate} Hz, "
                f"falling back to {native_rate} Hz with software resampling. "
                f"If audio sounds bad, open config/voice.yml and under audio: set input_device to a "
                f"device that natively supports {target_rate} Hz."
            )
            stream = self.pya.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=native_rate,
                input=True,
                input_device_index=self.input_device,
                frames_per_buffer=native_chunk,
            )
            return _ResamplingInputStream(stream, native_rate, target_rate)

    def open_output_stream(self):
        target_rate = self.config.receive_sample_rate
        try:
            return self.pya.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=target_rate,
                output=True,
                output_device_index=self.output_device,
            )
        except OSError as e:
            if not _is_invalid_sample_rate_error(e):
                raise
            try:
                info = self.pya.get_device_info_by_index(self.output_device)
                native_rate = int(info.get("defaultSampleRate", 48000))
                dev_name = info.get("name", f"#{self.output_device}")
            except Exception:
                native_rate = 48000
                dev_name = f"#{self.output_device}"
            if native_rate == target_rate:
                native_rate = 48000
            logger.warning(
                f"Speaker '{dev_name}' wont open at {target_rate} Hz, "
                f"falling back to {native_rate} Hz with software resampling. "
                f"If audio sounds bad, open config/voice.yml and under audio: set output_device to a "
                f"device that natively supports {target_rate} Hz."
            )
            stream = self.pya.open(
                format=pyaudio.paInt16,
                channels=1,
                rate=native_rate,
                output=True,
                output_device_index=self.output_device,
            )
            return _ResamplingOutputStream(stream, native_rate, target_rate)

    def is_music_playing(self) -> bool:
        """Check if music is currently playing (pygame or an external source)."""
        if self._external_music_active:
            return True
        if self._stream is not None and self._stream.alive:
            return True
        if not self._pygame_ready:
            return False
        return pygame.mixer.music.get_busy() or pygame.mixer.get_busy()

    def set_external_music_active(self, active: bool):
        """Mark that an external music source is producing audio.
        This makes is_music_playing() return True so the voice fade applies
        and other systems (idle chatbox, animations) yield."""
        if active and not self._external_music_active:
            self._external_music_started_at = time.time()
            self._music_start_time = self._external_music_started_at
            self._music_paused_at = None
        elif not active and self._external_music_active:
            # If only the external source was active, clear the start timer
            if not (self._pygame_ready and (pygame.mixer.music.get_busy() or pygame.mixer.get_busy())):
                self._music_start_time = None
            self._external_music_started_at = None
        self._external_music_active = active

    def get_voice_volume_multiplier(self) -> float:
        """Get the volume multiplier for AI voice based on music playing state.
        
        Returns:
            1.0 if no music playing
            1.0 → 0.0 fading during first 10s of music
            0.0 after 10s of music
        """
        if not self.is_music_playing():
            if self._music_paused_at is None:
                self._music_start_time = None
            return 1.0
        
        if self._music_start_time is None:
            return 1.0  # Music just started, wait for update
        
        elapsed = time.time() - self._music_start_time
        
        if elapsed < MUSIC_FADEOUT_START:
            return 1.0  # Full volume for first 2 seconds
        elif elapsed >= MUSIC_FADEOUT_END:
            return 0.0  # Muted after 10 seconds
        else:
            # Linear fade from 1.0 to 0.0 between 2s and 10s
            fade_progress = (elapsed - MUSIC_FADEOUT_START) / (MUSIC_FADEOUT_END - MUSIC_FADEOUT_START)
            return 1.0 - fade_progress

    def process_output_audio(self, data: bytes, gemini_voice: bool = False) -> bytes:
        """Process AI voice output with boost/distortion and music fade."""
        # Get volume multiplier based on music state
        voice_mult = self.get_voice_volume_multiplier()

        # If completely muted, return silence
        if voice_mult == 0.0:
            return b'\x00' * len(data)

        samples = np.frombuffer(data, dtype=np.int16).astype(np.float32)

        if gemini_voice:
            hiss = self._get_hiss_filter()
            if hiss is not None:
                samples = hiss.process(samples)

        # Apply boost if set
        if self.boost_level > 0:
            gain = 1.0 + (self.boost_level * 0.8)
            samples *= gain
            if self.boost_level >= 3:
                alpha = 0.15 + (self.boost_level * 0.03)
                boosted = np.zeros_like(samples)
                boosted[0] = samples[0]
                for i in range(1, len(samples)):
                    boosted[i] = alpha * samples[i] + (1 - alpha) * boosted[i - 1]
                samples = samples + boosted * (self.boost_level * 0.3)
            if self.boost_level >= 2:
                max_val = 32767.0
                samples = np.tanh(samples / max_val * (1 + self.boost_level * 0.2)) * max_val
        
        # Apply music fade multiplier
        if voice_mult < 1.0:
            samples *= voice_mult
        
        if self._pitch_semitones != 0.0 and self.config.get("audio", "pitch_shift", "enabled", default=False):
            if self._pitch_shifter is None:
                self._pitch_shifter = _PitchShifter(self.config.receive_sample_rate)
            samples = self._pitch_shifter.process(samples, self._pitch_semitones)

        # Low quality mic effect: downsample, bitcrush, noise, bandpass
        if self._low_quality:
            samples = self._apply_low_quality(samples)

        samples = np.clip(samples, -32767, 32767).astype(np.int16)
        return samples.tobytes()

    def set_pitch(self, semitones: float):
        max_st = self.config.get("audio", "pitch_shift", "max_semitones", default=12)
        self._pitch_semitones = max(-max_st, min(max_st, semitones))
        if self._pitch_shifter is not None:
            self._pitch_shifter.reset()
        logger.info(f"Voice pitch set to {self._pitch_semitones:+.1f} semitones")

    def get_pitch(self) -> float:
        return self._pitch_semitones

    def set_boost(self, level: int):
        self.boost_level = max(0, min(10, level))
        logger.info(f"Voice boost set to {self.boost_level}")

    def set_low_quality(self, enabled: bool, **kwargs):
        self._low_quality = enabled
        if "downsample" in kwargs:
            self._lq_downsample = max(1, min(8, int(kwargs["downsample"])))
        if "bitcrush" in kwargs:
            self._lq_bitcrush = max(16.0, min(1024.0, float(kwargs["bitcrush"])))
        if "noise" in kwargs:
            self._lq_noise = max(0.0, min(3000.0, float(kwargs["noise"])))
        if "glitch" in kwargs:
            self._lq_glitch = max(0.0, min(0.2, float(kwargs["glitch"])))
        logger.info(f"Low quality mic {'enabled' if enabled else 'disabled'}"
                     + (f" (ds={self._lq_downsample}, bc={self._lq_bitcrush}, "
                        f"noise={self._lq_noise}, glitch={self._lq_glitch})" if enabled else ""))

    def get_low_quality(self) -> bool:
        return self._low_quality

    def get_low_quality_settings(self) -> dict:
        return {
            "enabled": self._low_quality,
            "downsample": self._lq_downsample,
            "bitcrush": self._lq_bitcrush,
            "noise": self._lq_noise,
            "glitch": self._lq_glitch,
        }

    def _apply_low_quality(self, samples: np.ndarray) -> np.ndarray:
        # Downsample then back up (bitcrushing/aliasing)
        factor = self._lq_downsample
        if factor > 1:
            downsampled = samples[::factor]
            samples = np.repeat(downsampled, factor)[:len(samples)] if len(samples) > 0 else samples

        # Bitcrush: reduce bit depth
        step = self._lq_bitcrush
        samples = np.round(samples / step) * step

        # Add white noise
        if self._lq_noise > 0:
            noise = np.random.normal(0, self._lq_noise, len(samples)).astype(np.float32)
            samples = samples + noise

        # Simple bandpass via high-pass + low-pass (telephone band ~300-3400Hz)
        # Single-pole IIR filters for cheapness
        sr = self.config.receive_sample_rate
        # High-pass ~300Hz
        rc_hp = 1.0 / (2.0 * np.pi * 300.0)
        alpha_hp = rc_hp / (rc_hp + 1.0 / sr)
        hp_out = np.zeros_like(samples)
        prev_in = samples[0]
        prev_out = samples[0]
        for i in range(1, len(samples)):
            prev_out = alpha_hp * (prev_out + samples[i] - prev_in)
            prev_in = samples[i]
            hp_out[i] = prev_out
        # Low-pass ~3400Hz
        rc_lp = 1.0 / (2.0 * np.pi * 3400.0)
        alpha_lp = (1.0 / sr) / (rc_lp + 1.0 / sr)
        lp_out = np.zeros_like(hp_out)
        lp_out[0] = hp_out[0]
        for i in range(1, len(hp_out)):
            lp_out[i] = lp_out[i - 1] + alpha_lp * (hp_out[i] - lp_out[i - 1])

        # Random micro-glitches: occasionally repeat a small chunk
        if self._lq_glitch > 0 and np.random.random() < self._lq_glitch and len(lp_out) > 200:
            pos = np.random.randint(0, len(lp_out) - 100)
            lp_out[pos:pos + 50] = lp_out[pos:pos + 50][[0] * 50]  # stutter

        return lp_out

    def list_music(self) -> list[str]:
        from pathlib import Path
        music_dir = Path(self.config.music_dir)
        if not music_dir.exists():
            music_dir.mkdir(parents=True, exist_ok=True)
            return []
        exts = {".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac", ".wma"}
        files = []
        for filepath in music_dir.rglob("*"):
            if filepath.is_file() and filepath.suffix.lower() in exts:
                rel_path = filepath.relative_to(music_dir)
                files.append(str(rel_path))
        return sorted(files)

    def start_music_stream(self, name: str, volume: int = 50) -> bool:
        """Start playing a song that arrives in pieces, feed it with feed_music_stream."""
        from src.music_stream import MusicStream
        try:
            self._setup_pygame()
            self.stop_music()
            freq, _fmt, channels = pygame.mixer.get_init()
            self._current_volume = min(max(0, volume), 300)
            self._stream = MusicStream(freq, channels, self._current_volume,
                                       on_stall=self._stream_stalled, on_end=self._stream_ended)
        except Exception as e:
            logger.error(f"Music stream failed to start: {e}")
            self._stream = None
            return False
        self._music_start_time = time.time()
        self._music_paused_at = None
        self._current_song_name = name
        self._current_song_duration = 0.0
        self._lyrics = []
        logger.info(f"Streaming music: {name}")
        return True

    def feed_music_stream(self, samples, rate: int) -> bool:
        stream = self._stream
        if stream is None or not stream.alive:
            return False
        stream.feed(samples, rate)
        self._current_song_duration = stream.buffered_seconds
        return True

    def finish_music_stream(self):
        stream = self._stream
        if stream is not None and stream.alive:
            stream.finish()
            self._current_song_duration = stream.buffered_seconds

    def music_stream_active(self) -> bool:
        return self._stream is not None and self._stream.alive

    def set_music_lyrics(self, filename: str) -> int:
        """Load synced lyrics for whatever is playing now, returns how many lines loaded."""
        self._lyrics = self._load_srt(filename)
        return len(self._lyrics)

    def _stream_stalled(self, seconds: float):
        # the song waited on a chunk, push the clock so lyrics stay in sync
        if self._music_start_time is not None:
            self._music_start_time += seconds

    def _stream_ended(self):
        logger.info(f"Music stream finished: {self._current_song_name}")

    def _stop_stream(self):
        stream, self._stream = self._stream, None
        if stream is not None:
            stream.stop()

    def play_music(self, filename: str, volume: int = 50) -> bool:
        self._setup_pygame()
        self._stop_stream()
        filepath = os.path.join(self.config.music_dir, filename)
        if not os.path.exists(filepath):
            return False
        try:
            self._current_volume = min(max(0, volume), 300)
            vol_float = self._current_volume / 100.0
            self._music_start_time = time.time()
            self._music_paused_at = None
            
            # Store song name without extension
            self._current_song_name = os.path.splitext(os.path.basename(filename))[0]
            
            # Try to get duration using mutagen
            self._current_song_duration = self._get_audio_duration(filepath)
            
            # Load matching SRT lyrics
            self._lyrics = self._load_srt(filename)
            
            if vol_float <= 1.0:
                self._using_boosted_sound = False
                self._boosted_sound_channel = None
                pygame.mixer.music.load(filepath)
                pygame.mixer.music.set_volume(vol_float)
                pygame.mixer.music.play()
            else:
                self._using_boosted_sound = True
                sound = pygame.mixer.Sound(filepath)
                arr = pygame.sndarray.array(sound)
                arr = (arr.astype(np.float32) * vol_float).clip(-32767, 32767).astype(np.int16)
                boosted = pygame.sndarray.make_sound(arr)
                self._boosted_sound_channel = boosted.play()
            logger.info(f"Playing music: {filename} (duration: {self._current_song_duration:.1f}s)")
            return True
        except Exception as e:
            self._music_start_time = None
            self._music_paused_at = None
            self._current_song_name = None
            self._current_song_duration = None
            self._lyrics = []
            logger.error(f"Music playback failed: {e}")
            return False

    def _get_audio_duration(self, filepath: str) -> float:
        """Get audio file duration in seconds."""
        try:
            from mutagen import File
            audio = File(filepath)
            if audio is not None and audio.info is not None:
                return audio.info.length
        except Exception:
            pass
        
        # Fallback: try pygame.mixer.Sound for shorter files
        try:
            self._setup_pygame()
            sound = pygame.mixer.Sound(filepath)
            return sound.get_length()
        except Exception:
            pass
        
        return 0.0

    def _parse_srt_time(self, ts: str) -> float:
        """Parse SRT timestamp (HH:MM:SS,mmm) to seconds."""
        m = re.match(r"(\d+):(\d+):(\d+)[,.](\d+)", ts.strip())
        if not m:
            return 0.0
        h, mi, s, ms = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
        return h * 3600 + mi * 60 + s + ms / 1000.0

    def _load_srt(self, music_filename: str) -> list:
        """Load matching .srt from sfx/music/srt/ for the given music file."""
        from pathlib import Path
        stem = Path(music_filename).stem
        srt_path = Path(self.config.music_dir) / "srt" / f"{stem}.srt"
        if not srt_path.exists():
            return []
        try:
            text = srt_path.read_text(encoding="utf-8")
            entries = []
            blocks = re.split(r"\n\s*\n", text.strip())
            for block in blocks:
                lines = block.strip().split("\n")
                if len(lines) < 3:
                    continue
                time_line = lines[1]
                arrow = re.split(r"\s*-->\s*", time_line)
                if len(arrow) != 2:
                    continue
                start = self._parse_srt_time(arrow[0])
                end = self._parse_srt_time(arrow[1])
                lyric = " ".join(lines[2:]).strip()
                if lyric:
                    entries.append((start, end, lyric))
            if entries:
                logger.info(f"Loaded {len(entries)} lyric entries from {srt_path.name}")
            return entries
        except Exception as e:
            logger.warning(f"Failed to load SRT {srt_path}: {e}")
            return []

    def get_current_lyric(self) -> str | None:
        """Get the lyric line for the current playback position, or None."""
        if not self._lyrics or self._music_start_time is None:
            return None
        if self._music_paused_at is not None:
            pos = self._music_paused_at - self._music_start_time
        else:
            pos = time.time() - self._music_start_time
        for start, end, text in self._lyrics:
            if start <= pos < end:
                return text
        return None

    def get_music_progress(self) -> dict | None:
        """Get current music playback status.
        
        Returns:
            dict with keys: name, position, duration, progress (0.0-1.0)
            or None if no music playing (or only an external source)
        """
        if self._music_start_time is None:
            return None
        # External-only music reports progress via its own manager
        if self._external_music_active and self._current_song_name is None:
            return None
        
        # Handle paused state
        if self._music_paused_at is not None:
            position = self._music_paused_at - self._music_start_time
        elif not self.is_music_playing():
            return None
        else:
            position = time.time() - self._music_start_time
        duration = self._current_song_duration or 0.0
        progress = (position / duration) if duration > 0 else 0.0
        
        return {
            "song_name": self._current_song_name or "Unknown",
            "position": position,
            "duration": duration,
            "progress": min(1.0, progress),
        }

    def stop_music(self):
        self._stop_stream()
        if not self._pygame_ready:
            return
        pygame.mixer.music.stop()
        pygame.mixer.stop()
        self._music_start_time = None
        self._music_paused_at = None
        self._current_song_name = None
        self._current_song_duration = None
        self._using_boosted_sound = False
        self._boosted_sound_channel = None
        self._lyrics = []

    def pause_music(self) -> bool:
        """Pause currently playing music. Returns False if nothing is playing."""
        if not self.is_music_playing():
            return False

        if self.music_stream_active():
            self._stream.pause()
        elif self._using_boosted_sound:
            if self._boosted_sound_channel:
                self._boosted_sound_channel.pause()
        else:
            pygame.mixer.music.pause()
        
        # Track pause time for accurate progress
        if self._music_start_time:
            self._music_paused_at = time.time()
        
        logger.info("Music paused")
        return True

    def resume_music(self) -> bool:
        """Resume paused music. Returns False if nothing is paused."""
        if self._music_paused_at is None:
            return False

        if self.music_stream_active():
            self._stream.resume()
        elif self._using_boosted_sound:
            if self._boosted_sound_channel:
                self._boosted_sound_channel.unpause()
        else:
            pygame.mixer.music.unpause()
        
        # Adjust start time to account for pause duration
        if self._music_start_time and self._music_paused_at:
            pause_duration = time.time() - self._music_paused_at
            self._music_start_time += pause_duration
        
        self._music_paused_at = None
        logger.info("Music resumed")
        return True

    def set_music_volume(self, volume: int) -> bool:
        """Set music volume while playing (0-300). Returns False if nothing playing."""
        if not self.is_music_playing() and self._music_paused_at is None:
            return False
        
        self._current_volume = min(max(0, volume), 300)
        vol_float = self._current_volume / 100.0

        if self.music_stream_active():
            self._stream.set_volume(self._current_volume)
            return True

        # Note: For boosted mode (>100%), volume can only be changed at start
        # For normal mode, we can adjust in real-time
        if not self._using_boosted_sound:
            pygame.mixer.music.set_volume(min(vol_float, 1.0))
            logger.info(f"Music volume set to {self._current_volume}%")
            return True
        else:
            # For boosted mode, volume changes aren't fully supported mid-playback
            logger.info(f"Volume change requested to {self._current_volume}% (boosted mode - limited support)")
            return True

    def play_sfx_file(self, filepath: str, boost: int = 0) -> bool:
        self._setup_pygame()
        try:
            sound = pygame.mixer.Sound(filepath)
            if boost > 0:
                import numpy as np
                raw = pygame.sndarray.array(sound)
                samples = raw.astype(np.float32)
                gain = 1.0 + (boost * 0.8)
                samples *= gain
                if boost >= 3:
                    alpha = 0.15 + (boost * 0.03)
                    bass = np.zeros_like(samples)
                    bass[0] = samples[0]
                    for i in range(1, len(samples)):
                        bass[i] = alpha * samples[i] + (1 - alpha) * bass[i - 1]
                    samples = samples + bass * (boost * 0.3)
                if boost >= 2:
                    max_val = 32767.0
                    samples = np.tanh(samples / max_val * (1 + boost * 0.2)) * max_val
                samples = np.clip(samples, -32767, 32767).astype(np.int16)
                sound = pygame.sndarray.make_sound(samples)
                logger.info(f"SFX boost applied: level {boost}")
            sound.play()
            return True
        except Exception as e:
            logger.error(f"SFX playback failed: {e}")
            return False

    def stop_sfx(self):
        """Stop all currently playing sound effects."""
        if not self._pygame_ready:
            return
        pygame.mixer.stop()
        self._thinking_channel = None
        logger.info("All SFX playback stopped")

    def start_thinking_sound(self, source="thinking"):
        """Start playing the thinking sound effect with fade-in (looping).
        
        Args:
            source: "thinking" or "recall" -- checked against on_thinking/on_recall config.
        """
        if not self.config.thinking_sound_enabled:
            return
        if source == "thinking" and not self.config.thinking_sound_on_thinking:
            return
        if source == "recall" and not self.config.thinking_sound_on_recall:
            return
        self._setup_pygame()
        filepath = self.config.thinking_sound_file
        if not os.path.exists(filepath):
            logger.warning(f"Thinking sound file not found: {filepath}")
            return
        if self._thinking_channel and self._thinking_channel.get_busy():
            return  # Already playing
        try:
            if self._thinking_sound is None:
                self._thinking_sound = pygame.mixer.Sound(filepath)
            vol = min(max(0, self.config.thinking_sound_volume), 100) / 100.0
            self._thinking_sound.set_volume(vol)
            fade_in = self.config.thinking_sound_fade_in_ms
            self._thinking_channel = self._thinking_sound.play(loops=-1, fade_ms=fade_in)
            logger.debug("Thinking sound started")
        except Exception as e:
            logger.error(f"Failed to start thinking sound: {e}")

    def stop_thinking_sound(self):
        """Stop the thinking sound effect with fade-out."""
        if self._thinking_channel and self._thinking_channel.get_busy():
            fade_out = self.config.thinking_sound_fade_out_ms if self.config.thinking_sound_enabled else 800
            self._thinking_channel.fadeout(fade_out)
            self._thinking_channel = None
            logger.debug("Thinking sound stopping (fade out)")

    def cleanup(self):
        if self._pygame_ready:
            pygame.mixer.quit()
        self.pya.terminate()
