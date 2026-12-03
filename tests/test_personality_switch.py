import asyncio

import yaml

from src.personalities import PersonalityManager
from src.web.models import PersonalityInput
from src.web.routes import core


class FakeSession:
    supports_context_updates = True

    def __init__(self):
        self._session = object()
        self.updates = 0
        self.sent = []

    async def update_context(self, system_instruction=True, tools=False):
        self.updates += 1
        return True

    async def send_client_content_safe(self, turns, turn_complete=True):
        self.sent.append(turns.parts[0].text)


def _mgr(tmp_path):
    f = tmp_path / "personalities.yml"
    f.write_text(yaml.safe_dump({"viktor": {"name": "Viktor", "prompt": "You are Viktor from Moscow."}}), encoding="utf-8")
    return PersonalityManager(f)


def test_web_switch_updates_prompt_and_still_nudges(tmp_path, monkeypatch):
    session = FakeSession()
    monkeypatch.setitem(core.shared_state, "personality_mgr", _mgr(tmp_path))
    monkeypatch.setitem(core.shared_state, "session", session)

    async def no_broadcast():
        return None

    monkeypatch.setattr(core, "broadcast_state", no_broadcast)
    out = asyncio.run(core.switch_personality(PersonalityInput(personality="viktor")))
    assert out["result"] == "ok"
    assert session.updates == 1
    assert len(session.sent) == 1 and "Viktor from Moscow" in session.sent[0]


def test_active_block_overrides_base_persona(tmp_path):
    mgr = _mgr(tmp_path)
    assert mgr.get_active_prompt_block() == ""
    mgr.switch("viktor")
    block = mgr.get_active_prompt_block()
    assert block.startswith("ACTIVE PERSONALITY OVERRIDE") and "accent" in block and "Viktor from Moscow" in block
