import logging
from datetime import datetime
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

BOT_DIR = Path(__file__).parent
PROMPTS_DIR = BOT_DIR / "prompts"


# Hardcoded internal-command rule appended to every assembled system
# prompt. Lives in code (not appends.yml) so users cant accidentally
# delete it and break mid-session steering from plugins or commands.
_SYSTEM_INSTRUCTION_RULE = (
    "INTERNAL COMMANDS: Any user message that begins with \"SYSTEM INSTRUCTION:\" "
    "(or with \"Personality update\") is an internal control signal, not something "
    "a real person said. Silently obey what comes after the colon. Never type it in "
    "chat, never repeat it, never quote it, never paraphrase it, never say the words "
    "\"system instruction\". Do not acknowledge it (no \"Understood\", \"Switching\", "
    "\"Got it\"). Just do the thing. If your reply would mention the instruction text "
    "in any form, you have failed."
)


class BotConfig:
    def __init__(self, path=None):
        if path is None:
            path = BOT_DIR / "config.yml"
        with open(path, encoding="utf-8") as f:
            self._data = yaml.safe_load(f) or {}
        self._keys = [self._data["gemini"]["api_key"]]
        backup = self._data["gemini"].get("backup_keys") or []
        if backup:
            self._keys.extend(backup)
        self._key_index = 0
        self._prompts = self._load_prompts()
        self._appends = self._load_appends()

    def _load_prompts(self) -> dict:
        prompts_file = PROMPTS_DIR / "prompts.yml"
        if prompts_file.exists():
            with open(prompts_file, encoding="utf-8") as f:
                return yaml.safe_load(f) or {}
        return {}

    def _load_appends(self) -> list:
        appends_file = PROMPTS_DIR / "appends.yml"
        if appends_file.exists():
            with open(appends_file, encoding="utf-8") as f:
                return yaml.safe_load(f) or []
        return []

    def get(self, *keys, default=None):
        val = self._data
        for k in keys:
            if isinstance(val, dict):
                val = val.get(k, default)
            else:
                return default
        return val

    @property
    def discord_token(self):
        return self._data.get("discord_token", "")

    @property
    def authorized_users(self):
        raw = self._data.get("authorized_users", [])
        return [str(uid) for uid in raw]

    @property
    def api_key(self):
        return self._keys[self._key_index]

    @property
    def key_count(self):
        return len(self._keys)

    def rotate_key(self):
        old_idx = self._key_index
        self._key_index = (self._key_index + 1) % len(self._keys)
        if self._key_index != old_idx:
            logger.info(f"Rotated to API key index {self._key_index}")
        return self.api_key

    @property
    def model(self):
        return self.get("gemini", "model", default="gemini-2.5-flash-native-audio-preview-09-2025")

    @property
    def voice(self):
        return self.get("gemini", "voice", default="Puck")

    @property
    def system_prompt(self):
        return self.build_system_instruction()

    def build_system_instruction(self, personality_mgr=None, discord_username=None):
        prompt_name = self.get("gemini", "prompt", default="normal")
        raw = self._prompts.get(prompt_name, "")
        if isinstance(raw, dict):
            base = raw.get("prompt", "")
        else:
            base = str(raw) if raw else ""
        if not base:
            # Fall back to inline system_prompt if no named prompt found
            base = self.get("gemini", "system_prompt", default="You are a friendly AI chatting on Discord.")
            if base:
                return base

        parts = [base.strip()]
        personalities_text = ""
        if personality_mgr:
            personalities_text = personality_mgr.get_available_text()

        memories_text = ""
        if self.memory_enabled:
            try:
                from src.memory import get_memory_content_for_prompt
                memories_text = get_memory_content_for_prompt(self.prompt_memory_count)
            except Exception as e:
                logger.warning(f"Failed to get memories for prompt: {e}")

        for append in self._appends:
            if not append.get("enabled", True):
                continue
            content = append.get("content", "")
            content = content.replace("{date}", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            content = content.replace("{available_personalities}", personalities_text)
            content = content.replace("{memories}", memories_text)
            content = content.replace("{discord_username}", discord_username or "unknown")
            parts.append(content.strip())

        # Plugins can inject Discord-scoped context via
        # ctx.discord.register_prompt_contributor(). Failures swallowed
        # in collect_discord_prompt_contributions so a broken plugin
        # cant kill the bot's prompt build.
        try:
            from src.plugins import collect_discord_prompt_contributions
            for extra in collect_discord_prompt_contributions():
                if extra:
                    parts.append(extra)
        except Exception as e:
            logger.warning(f"discord plugin prompt contributors failed: {e}")

        # Always-on internal command handling rule, baked into code so
        # it cant be deleted from appends.yml. Last so it sits at the
        # bottom of the assembled prompt.
        parts.append(_SYSTEM_INSTRUCTION_RULE)

        return "\n\n".join(parts)

    @property
    def prompt_memory_count(self):
        return self.get("memory", "prompt_memory_count", default=10)

    @property
    def temperature(self):
        return self.get("gemini", "temperature")

    @property
    def top_p(self):
        return self.get("gemini", "top_p")

    @property
    def top_k(self):
        return self.get("gemini", "top_k")

    @property
    def max_output_tokens(self):
        return self.get("gemini", "max_output_tokens")

    @property
    def model_capabilities(self):
        """What the configured Live model actually accepts. See src/model_caps.py."""
        from src.model_caps import resolve_model
        level = self.thinking_level if self.thinking_enabled else None
        return resolve_model(self.model, level)

    def resolve_thinking_config(self):
        """(ThinkingConfig kwargs or None, CompatNote list) for the current model."""
        from src.model_caps import resolve_thinking
        return resolve_thinking(
            self.model_capabilities,
            enabled=self.thinking_enabled,
            budget=self.thinking_budget,
            level=self.thinking_level,
            include_thoughts=self.thinking_include_thoughts,
        )

    @property
    def thinking_enabled(self):
        return bool(self.get("gemini", "thinking", "enabled", default=True))

    @property
    def thinking_budget(self):
        return self.get("gemini", "thinking", "budget")

    @property
    def thinking_level(self):
        return self.get("gemini", "thinking", "level")

    @property
    def thinking_include_thoughts(self):
        return bool(self.get("gemini", "thinking", "include_thoughts", default=False))

    @property
    def uses_realtime_text(self):
        """True when text must go out via send_realtime_input, not send_client_content."""
        return self.model_capabilities.text_input == "realtime"

    def behavior_for_tool(self, name):
        """FunctionDeclaration.behavior for a bot tool. No tools.yml here, so
        every tool is auto and just follows whatever the model needs."""
        from src.model_caps import resolve_tool_behavior
        behavior, _reason = resolve_tool_behavior(self.model_capabilities, "auto")
        return behavior

    @property
    def is_31_model(self):
        # legacy alias kept so older call sites dont break
        return self.uses_realtime_text

    @property
    def compression_enabled(self):
        return self.get("gemini", "context_window_compression", "enabled", default=True)

    @property
    def compression_trigger_tokens(self):
        return self.get("gemini", "context_window_compression", "trigger_tokens")

    @property
    def compression_target_tokens(self):
        return self.get("gemini", "context_window_compression", "target_tokens")

    @property
    def auto_respond_dms(self):
        return self.get("behavior", "auto_respond_dms", default=True)

    @property
    def typing_delay_ms(self):
        return self.get("behavior", "typing_delay_ms", default=1500)

    @property
    def batch_window_ms(self):
        return self.get("behavior", "batch_window_ms", default=3000)

    @property
    def max_message_length(self):
        return self.get("behavior", "max_message_length", default=2000)

    @property
    def response_cooldown(self):
        return self.get("behavior", "response_cooldown", default=2.0)

    @property
    def show_reconnecting(self):
        return self.get("behavior", "show_reconnecting", default=False)

    @property
    def context_message_count(self):
        return self.get("behavior", "context_message_count", default=15)

    @property
    def discord_rag_enabled(self):
        return self.get("discord_rag", "enabled", default=False)

    @property
    def discord_rag_auto_inject(self):
        return self.get("discord_rag", "auto_inject", default=True)

    @property
    def discord_rag_auto_timeout_seconds(self):
        return float(self.get("discord_rag", "auto_timeout_seconds", default=4.0))

    @property
    def discord_rag_backfill_on_startup(self):
        return self.get("discord_rag", "backfill_on_startup", default=True)

    @property
    def memory_enabled(self):
        return self.get("memory", "enabled", default=True)

    @property
    def memory_key_prefix(self):
        return self.get("memory", "key_prefix", default="discord_")

    @property
    def relay_enabled(self):
        return self.get("relay", "enabled", default=True)

    @property
    def conversations_enabled(self):
        return self.get("conversations", "enabled", default=True)

    @property
    def conversations_dir(self):
        return self.get("conversations", "save_dir", default="discord_bot/data/conversations")

    @property
    def conversation_persistence_enabled(self):
        # off by default for privacy. flip on under privacy.save_conversations
        # to write per channel JSON transcripts to discord_bot/data/conversations/.
        # in memory history is always kept so the model still gets context.
        return bool(self.get("privacy", "save_conversations", default=False))

    @property
    def klipy_enabled(self):
        return self.get("klipy", "enabled", default=True)

    @property
    def klipy_app_key(self):
        value = str(self.get("klipy", "app_key", default="") or "").strip()
        if value.upper().startswith("YOUR_"):
            return ""
        return value

    @property
    def klipy_customer_id(self):
        return str(self.get("klipy", "customer_id", default="") or "").strip()

    @property
    def klipy_locale(self):
        return str(self.get("klipy", "locale", default="us") or "us").strip()

    @property
    def klipy_content_filter(self):
        return str(self.get("klipy", "content_filter", default="high") or "high").strip()

    @property
    def klipy_preferred_size(self):
        return str(self.get("klipy", "preferred_size", default="md") or "md").strip()

    @property
    def klipy_preferred_format(self):
        return str(self.get("klipy", "preferred_format", default="gif") or "gif").strip()

    @property
    def klipy_format_filter(self):
        return str(self.get("klipy", "format_filter", default="gif,webp,mp4") or "").strip()

    @property
    def klipy_attribution(self):
        return self.get("klipy", "attribution", default=True)

    @property
    def log_level(self):
        return self.get("log_level", default="INFO")

    @property
    def embed_webhook_url(self):
        return self.get("embed_webhook_url", default="")
