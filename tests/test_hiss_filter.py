import numpy as np

from src.audio import _HissFilter

SR = 24000


def _tone(freq, seconds=1.0):
    t = np.arange(int(SR * seconds)) / SR
    return (np.sin(2 * np.pi * freq * t) * 10000).astype(np.float32)


def _gain_db(freq, filt):
    x = _tone(freq)
    y = np.concatenate([filt.process(x[i:i + 960]) for i in range(0, len(x), 960)])
    tail = slice(SR // 2, None)
    return 20 * np.log10(np.sqrt(np.mean(y[tail] ** 2)) / np.sqrt(np.mean(x[tail] ** 2)))


def _default():
    return _HissFilter(SR, 10100, 10, 1.4, 9000, 4)


def test_cuts_the_10k_static():
    assert _gain_db(10100, _default()) < -10


def test_leaves_speech_range_alone():
    for f in (200, 1000, 3000):
        assert abs(_gain_db(f, _default())) < 0.5


def test_zero_settings_pass_through():
    filt = _HissFilter(SR, 10100, 0, 1.4, 9000, 0)
    x = _tone(10100, 0.1)
    assert np.array_equal(filt.process(x), x)
