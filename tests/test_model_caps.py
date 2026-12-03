"""Model capability profile tests, no network."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.model_caps import (  # noqa: E402
    resolve_model,
    resolve_proactive_video,
    resolve_thinking,
    resolve_tool_behavior,
    resolve_tool_scheduling,
    resolve_voice,
)


def test_gemini4_fast_mode_by_default():
    for level in (None, "minimal"):
        caps = resolve_model("gemini-4-live", level)
        assert caps.family == "4" and not caps.deep_thinking
        assert caps.async_tools == "optional" and caps.tool_scheduling and caps.turn_complete_is_idle
        assert resolve_tool_behavior(caps, "blocking") == ("BLOCKING", None)


def test_gemini4_deep_mode_from_thinking_level():
    for level in ("low", "medium", "high", "xhigh"):
        caps = resolve_model("gemini-4-live", level)
        assert caps.deep_thinking and caps.family == "4-deep-thinking"
        assert resolve_tool_behavior(caps, "blocking") == ("NON_BLOCKING", "forced_async")
        assert resolve_tool_scheduling(caps, "silent", "NON_BLOCKING") == (None, "no_scheduling")
        assert caps.turn_complete_is_idle is False


def test_gemini4_thinking_snaps_xhigh_and_drops_budget():
    caps = resolve_model("gemini-4-live", "xhigh")
    kwargs, notes = resolve_thinking(caps, budget=1024, level="xhigh")
    assert kwargs == {"thinking_level": "high"}
    assert len(notes) == 2


def test_future_gen4_name_gets_gemini4_profile():
    caps = resolve_model("gemini-4.2-live-preview")
    assert not caps.known and caps.context_updates and caps.proactive_video


def test_older_models_keep_their_profiles():
    assert resolve_model("gemini-3.8-live", "high").family == "3.8"
    assert resolve_model("gemini-3.8-live-extended-thinking").async_tools == "required"
    assert not resolve_model("gemini-3.1-flash-live-preview").context_updates


def test_voice_ids_only_on_gemini4():
    assert resolve_voice(resolve_model("gemini-4-live"), "voice_abc")[:2] == ("voice", "voice_abc")
    assert resolve_voice(resolve_model("gemini-4-live"), "achird")[:2] == ("prebuilt", "achird")
    field, voice, notes = resolve_voice(resolve_model("gemini-3.8-live"), "voicekey_abc")
    assert (field, voice) == ("prebuilt", "Puck") and notes


def test_proactive_video_only_on_gemini4():
    assert resolve_proactive_video(resolve_model("gemini-4-live"), True) == (True, [])
    assert resolve_proactive_video(resolve_model("gemini-4-live"), None) == (None, [])
    value, notes = resolve_proactive_video(resolve_model("gemini-3.8-live"), True)
    assert value is None and notes
