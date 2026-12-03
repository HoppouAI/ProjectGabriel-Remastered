import asyncio

from src.gemini_live.config_builder import ConfigBuilderMixin
from src.gemini_live.vision import VisionLoopMixin
from src.model_caps import resolve_model, resolve_proactive_video


class FakeCfg:
    def __init__(self, model, realtime, proactive=None, vision=True):
        self.model_capabilities = resolve_model(model, "minimal")
        self.realtime_video = realtime
        self.vision_enabled = vision
        self.proactive_video = proactive
        self.enable_affective_dialog = None
        self.proactivity = None
        self.vision_interval = 1.0
        self.vision_pause_on_output = True
        self.vision_pause_on_idle = True
        self.vision_idle_interval = 15.0
        self.vision_monitor = 1

    @property
    def realtime_video_active(self):
        return self.realtime_video and self.vision_enabled and self.model_capabilities.proactive_video

    def resolve_proactive_video(self):
        requested = True if self.realtime_video_active else self.proactive_video
        return resolve_proactive_video(self.model_capabilities, requested)


class Builder(ConfigBuilderMixin):
    def __init__(self, cfg):
        self.config = cfg


def test_realtime_sends_audio_and_video_proactivity_on_gemini4():
    b = Builder(FakeCfg("gemini-4-live", realtime=True))
    p = b._build_proactivity(False)
    assert p.proactive_audio is True and p.proactive_video is True
    assert b._needs_alpha_api()


def test_realtime_is_ignored_on_older_models():
    for model in ("gemini-3.8-live", "gemini-3.1-flash-live-preview"):
        b = Builder(FakeCfg(model, realtime=True))
        assert not b.config.realtime_video_active
        assert b._build_proactivity(False) is None


def test_realtime_needs_vision():
    b = Builder(FakeCfg("gemini-4-live", realtime=True, vision=False))
    assert not b.config.realtime_video_active


def test_plain_proactive_video_unchanged():
    p = Builder(FakeCfg("gemini-4-live", realtime=False, proactive=True))._build_proactivity(False)
    assert p.proactive_video is True and p.proactive_audio is None


class Watcher(VisionLoopMixin):
    def __init__(self, cfg):
        self.config = cfg
        self._out_queue = asyncio.Queue(maxsize=50)
        self._speaking = True
        self._is_idle = True
        self.tool_handler = None
        self.frames = 0

    def _capture_screen_frame(self):
        self.frames += 1
        return b"jpg"


def test_realtime_keeps_streaming_while_talking_and_idle(monkeypatch):
    import src.gemini_live.vision as vision
    monkeypatch.setattr(vision, "REALTIME_VIDEO_INTERVAL", 0.05)

    async def go():
        w = Watcher(FakeCfg("gemini-4-live", realtime=True))
        task = asyncio.create_task(w._capture_screen_loop())
        await asyncio.sleep(0.32)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return w

    w = asyncio.run(go())
    assert w.frames >= 5, "frames stopped while he was talking or idle"
    assert w._out_queue.qsize() == w.frames
