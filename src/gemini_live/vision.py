"""Screen capture loop that feeds jpeg frames into the live session's realtime queue."""

import asyncio
import io
import logging

import mss
from PIL import Image

logger = logging.getLogger(__name__)

# live api takes at most 1 frame a second
REALTIME_VIDEO_INTERVAL = 1.0


class VisionLoopMixin:
    def _capture_screen_frame(self):
        try:
            with mss.mss() as sct:
                monitor_idx = self.config.vision_monitor
                if monitor_idx >= len(sct.monitors):
                    monitor_idx = 0
                monitor = sct.monitors[monitor_idx]
                screenshot = sct.grab(monitor)
                img = Image.frombytes("RGB", screenshot.size, screenshot.rgb)
                caps = self.config.model_capabilities
                max_size = self.config.vision_max_size
                # newer models burn more tokens per frame, so cap the size and quality
                if caps.vision_token_cap:
                    max_size = min(max_size, caps.vision_max_size)
                if img.width > max_size or img.height > max_size:
                    img.thumbnail([max_size, max_size])
                buffer = io.BytesIO()
                quality = self.config.vision_quality
                if caps.vision_token_cap:
                    quality = min(quality, caps.vision_quality)
                img.save(buffer, format="JPEG", quality=quality)
                buffer.seek(0)
                return buffer.read()
        except Exception as e:
            logger.error(f"Screen capture error: {e}")
            return None

    async def _capture_screen_loop(self):
        with mss.mss() as sct:
            monitor_idx = self.config.vision_monitor
            if monitor_idx >= len(sct.monitors):
                logger.warning(f"Monitor {monitor_idx} not found, using monitor 0")
                monitor_idx = 0
            monitor = sct.monitors[monitor_idx]
            logger.debug(f"Capturing monitor {monitor_idx}: {monitor['width']}x{monitor['height']}")
        interval = self.config.vision_interval
        caps = self.config.model_capabilities
        realtime = self.config.realtime_video_active
        pause_on_output = self.config.vision_pause_on_output
        pause_on_idle = self.config.vision_pause_on_idle
        idle_interval = self.config.vision_idle_interval
        if realtime:
            # proactive video reacts per frame, so give it the steady max rate the api takes
            interval = REALTIME_VIDEO_INTERVAL
            pause_on_output = False
            pause_on_idle = False
            logger.info(f"Realtime video: steady {1 / interval:g} fps, no idle slowdown, keeps watching while he talks")
        elif caps.vision_token_cap and interval < caps.vision_min_interval:
            # newer models cost more per frame, so slow the loop down unless the user asked for faster
            interval = caps.vision_min_interval
            logger.info(f"Vision interval increased to {interval}s for {caps.family} models (token optimization)")
        if pause_on_output:
            logger.debug("Vision pause enabled (skips frames during speech/music, not live music)")
        if pause_on_idle:
            logger.debug(f"Vision slows to {idle_interval}s interval when idle (normal: {interval}s)")
        loop = asyncio.get_running_loop()
        try:
            while True:
                started = loop.time()
                current_interval = interval
                # Slow down when AI is idle (nobody talking, no active tasks)
                if pause_on_idle and self._is_idle:
                    current_interval = idle_interval
                # Skip frame when AI is speaking or music is playing (unless live music is active)
                if pause_on_output:
                    music_gen = getattr(self.tool_handler, 'music_gen', None)
                    music_gen_active = music_gen.is_active if music_gen else False
                    if not music_gen_active:
                        if self._speaking or self.audio.is_music_playing():
                            await asyncio.sleep(current_interval)
                            continue
                frame = await asyncio.to_thread(self._capture_screen_frame)
                if frame:
                    try:
                        self._out_queue.put_nowait(("video", frame))
                    except asyncio.QueueFull:
                        try:
                            self._out_queue.get_nowait()
                        except asyncio.QueueEmpty:
                            pass
                        try:
                            self._out_queue.put_nowait(("video", frame))
                        except asyncio.QueueFull:
                            pass
                if realtime:
                    await asyncio.sleep(max(0.0, current_interval - (loop.time() - started)))
                else:
                    await asyncio.sleep(current_interval)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            logger.error(f"Screen capture loop error: {e}")
            raise
