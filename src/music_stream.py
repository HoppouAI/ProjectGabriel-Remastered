"""Plays a song while it is still being generated, chunk by chunk, on a reserved pygame channel."""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from math import gcd
from typing import Callable, Optional

import numpy as np
import pygame
from scipy.signal import resample_poly

logger = logging.getLogger(__name__)

STREAM_CHANNEL = 0
_TICK = 0.04


class StreamResampler:
    """Resamples a stream in pieces without clicks where the pieces meet."""

    def __init__(self, src_rate: int, dst_rate: int, channels: int):
        g = gcd(src_rate, dst_rate)
        self.up, self.down = dst_rate // g, src_rate // g
        self.channels = channels
        self.passthrough = src_rate == dst_rate
        # context has to be a whole number of down blocks so output indices line up
        self.ctx = self.down * max(1, -(-256 // self.down))
        self._buf = np.zeros((self.ctx, channels), np.float32)
        self._head = self.ctx

    def push(self, x: np.ndarray, final: bool = False) -> np.ndarray:
        x = np.asarray(x, np.float32).reshape(-1, self.channels)
        if self.passthrough:
            return x
        buf = np.concatenate([self._buf, x])
        if final:
            tail = (len(buf) - self._head) % self.down
            pad = self.ctx + ((self.down - tail) % self.down)
            buf = np.concatenate([buf, np.zeros((pad, self.channels), np.float32)])
        n = ((len(buf) - self.ctx - self._head) // self.down) * self.down
        if n <= 0:
            self._buf = buf
            return np.zeros((0, self.channels), np.float32)
        seg = buf[self._head - self.ctx: self._head + n + self.ctx]
        y = resample_poly(seg, self.up, self.down, axis=0)
        skip = self.ctx * self.up // self.down
        out = y[skip: skip + n * self.up // self.down]
        self._buf = buf[self._head + n - self.ctx:]
        self._head = self.ctx
        return out


class MusicStream:
    """Feeds decoded chunks into one pygame channel, waits out gaps, ends once the last chunk is played."""

    def __init__(self, mixer_rate: int, mixer_channels: int, volume: int,
                 on_stall: Callable[[float], None], on_end: Callable[[], None]):
        pygame.mixer.set_reserved(STREAM_CHANNEL + 1)
        self._channel = pygame.mixer.Channel(STREAM_CHANNEL)
        self._channel.stop()
        self._rate = mixer_rate
        self._channels = mixer_channels
        self._volume = volume
        self._on_stall = on_stall
        self._on_end = on_end
        self._pending: deque = deque()
        self._resampler: Optional[StreamResampler] = None
        self._lock = threading.Lock()
        self._final = False
        self._stopped = False
        self._paused = False
        self._started = False
        self._stall_since: Optional[float] = None
        self.buffered_seconds = 0.0
        self._thread = threading.Thread(target=self._run, name="music-stream", daemon=True)
        self._thread.start()

    @property
    def alive(self) -> bool:
        return not self._stopped

    @property
    def stalled(self) -> bool:
        return self._stall_since is not None

    def feed(self, samples: np.ndarray, rate: int, final: bool = False):
        """samples are int16 or float in int16 range, shaped (frames, channels)."""
        samples = np.asarray(samples)
        if samples.ndim == 1:
            samples = samples[:, None]
        if samples.shape[1] != self._channels:
            samples = np.repeat(samples[:, :1], self._channels, axis=1) if samples.shape[1] == 1 \
                else samples[:, :self._channels]
        with self._lock:
            if self._stopped:
                return
            if self._resampler is None:
                self._resampler = StreamResampler(int(rate), self._rate, self._channels)
            out = self._resampler.push(samples, final=final)
            if len(out):
                self._pending.append(self._sound(out))
                self.buffered_seconds += len(out) / self._rate
            if final:
                self._final = True

    def finish(self):
        with self._lock:
            if self._stopped or self._final:
                return
            if self._resampler is not None:
                out = self._resampler.push(np.zeros((0, self._channels)), final=True)
                if len(out):
                    self._pending.append(self._sound(out))
                    self.buffered_seconds += len(out) / self._rate
            self._final = True

    def set_volume(self, volume: int):
        with self._lock:
            self._volume = volume
            level = self._level()
            for sound in (self._channel.get_sound(), self._channel.get_queue(), *self._pending):
                if sound is not None:
                    sound.set_volume(level)

    def pause(self):
        with self._lock:
            self._paused = True
            self._channel.pause()

    def resume(self):
        with self._lock:
            self._paused = False
            self._channel.unpause()

    def stop(self):
        with self._lock:
            self._stopped = True
            self._pending.clear()
            self._channel.stop()

    def _level(self) -> float:
        return min(1.0, max(0.0, self._volume / 100.0))

    def _sound(self, pcm: np.ndarray):
        # above 100 the samples get the extra gain, pygame volume tops out at 1.0
        gain = max(1.0, self._volume / 100.0)
        arr = np.clip(pcm * gain, -32767, 32767).astype(np.int16)
        sound = pygame.sndarray.make_sound(np.ascontiguousarray(arr))
        sound.set_volume(self._level())
        return sound

    def _run(self):
        while True:
            ended = False
            with self._lock:
                if self._stopped:
                    return
                if not self._paused:
                    ended = self._tick()
            if ended:
                self._on_end()
                return
            time.sleep(_TICK)

    def _tick(self) -> bool:
        ch = self._channel
        if ch.get_busy():
            if ch.get_queue() is None and self._pending:
                ch.queue(self._pending.popleft())
            return False
        if self._pending:
            ch.play(self._pending.popleft())
            if self._pending:
                ch.queue(self._pending.popleft())
            if self._stall_since is not None:
                self._on_stall(time.time() - self._stall_since)
                self._stall_since = None
            self._started = True
            return False
        if self._final:
            self._stopped = True
            return True
        if self._started and self._stall_since is None:
            self._stall_since = time.time()
            logger.info("music stream waiting on the next chunk")
        return False
