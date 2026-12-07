import os
import threading
import time

import numpy as np
import pytest
from scipy.signal import resample_poly

from src.music_stream import StreamResampler


def _tone(seconds, rate=48000):
    t = np.arange(int(seconds * rate)) / rate
    left = np.sin(2 * np.pi * 440 * t) * 12000
    right = np.sin(2 * np.pi * 660 * t) * 12000
    return np.stack([left, right], axis=1).astype(np.float32)


def test_chunked_resample_matches_one_shot():
    x = _tone(3.0)
    whole = resample_poly(x, 147, 160, axis=0)
    r = StreamResampler(48000, 44100, 2)
    sizes = [12345, 4800, 777, 40000, 1, 30000]
    parts, at = [], 0
    for n in sizes:
        parts.append(r.push(x[at:at + n]))
        at += n
    parts.append(r.push(x[at:], final=True))
    got = np.concatenate(parts)
    assert abs(len(got) - len(whole)) < 300
    n = min(len(got), len(whole)) - 400
    # joins between chunks must not click, so the interior matches the one shot version
    assert np.max(np.abs(got[400:n] - whole[400:n])) < 2.0


def test_same_rate_passes_through():
    x = _tone(0.1, 44100)
    r = StreamResampler(44100, 44100, 2)
    assert np.array_equal(r.push(x), x)


@pytest.fixture
def mixer():
    os.environ["SDL_AUDIODRIVER"] = "dummy"
    import pygame
    pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=2048)
    yield pygame
    pygame.mixer.quit()


def test_stream_waits_out_a_gap_then_ends(mixer):
    from src.music_stream import MusicStream
    stalls, ended = [], threading.Event()
    s = MusicStream(44100, 2, 80, on_stall=stalls.append, on_end=ended.set)
    s.feed(_tone(0.3), 48000)
    time.sleep(0.6)
    assert s.stalled and s.alive
    s.feed(_tone(0.3), 48000)
    s.finish()
    assert ended.wait(3.0)
    assert not s.alive
    assert stalls and stalls[0] > 0.1
    assert 0.55 < s.buffered_seconds < 0.65


def test_stop_ends_the_stream(mixer):
    from src.music_stream import MusicStream
    s = MusicStream(44100, 2, 150, on_stall=lambda _: None, on_end=lambda: None)
    s.feed(_tone(2.0), 48000)
    s.stop()
    time.sleep(0.1)
    assert not s.alive
