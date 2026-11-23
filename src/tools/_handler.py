import json
import logging

from google.genai import types

from src.emotions import handle_emotion_function_call

logger = logging.getLogger(__name__)

class ToolHandler:
    def __init__(self, audio_mgr, osc, tracker, personality_mgr, config=None):
        self.audio = audio_mgr
        self.osc = osc
        self.tracker = tracker
        self.wanderer = None
        self.personality = personality_mgr
        self.config = config
        self.session = None
        self.live_session = None
        self.vrchat_api = None
        self._current_avatar_id = None
        self.instance_monitor = None
        self.music_gen = None
        self.social_client = None
        self.mapping_service = None

        # Import all tool modules to trigger @register_tool
        from src.tools import (  # noqa: F401
            avatar_scaling,
            emotions_tools,
            mapping,
            memory_tools,
            motion,
            movement,
            music,
            personalities,
            soundboard,
            system,
            tool_results,
            tracker,
            voice,
            vrchat_api,
            wanderer,
            yap_mode,
        )
        from src.tools.tool_results import ToolResultStore
        from src.tools import discord as discord_tools  # noqa: F401
        from src.tools import music_gen as music_gen_tools  # noqa: F401
        from src.tools import social as social_tools  # noqa: F401
        from src.tools import time as time_tools  # noqa: F401
        from src.tools import web_search as web_search_tools  # noqa: F401
        from src.tools._base import get_registered_tools

        self.result_store = ToolResultStore(config)

        # Only instantiate tools that have at least one enabled declaration.
        # Tools whose entire declaration set is disabled in config/tools.yml
        # are skipped so we dont allocate state, run __init__ side effects,
        # or hold references for tools that gemini can never call anyway.
        self._tools = []
        skipped = 0
        for cls in get_registered_tools():
            try:
                probe = cls.__new__(cls)
                probe.handler = self
                decls = probe.declarations(config=config) or []
            except Exception:
                decls = []
            if not decls:
                # Tool self-gated itself off (eg discord disabled in config)
                continue
            if config is not None and hasattr(config, "is_tool_enabled"):
                if not any(config.is_tool_enabled(getattr(d, "name", "")) for d in decls):
                    skipped += 1
                    continue
            self._tools.append(cls(self))
        if skipped:
            logger.info(f"tool handler: skipped {skipped} tool class(es) with all declarations disabled")

        # meta tool router (gemini session only). when on, the model gets
        # searchTools + executeTool instead of every declaration up front
        self.meta_router = None
        if config is not None and getattr(config, "gemini_dynamic_tools", False):
            try:
                from src.tools.meta_router import MetaToolRouter
                self.meta_router = MetaToolRouter(config)
            except Exception as e:
                logger.warning(f"meta tool router init failed: {e}")

    def _get_vrchat_api(self):
        if self.vrchat_api is None:
            from src.vrchatapi import VRChatAPI
            self.vrchat_api = VRChatAPI(self.config)
        return self.vrchat_api

    async def handle(self, function_call) -> types.FunctionResponse:
        fr = await self._dispatch(function_call)
        if fr is not None and isinstance(fr.response, dict):
            fr.response = self.result_store.maybe_spill(fr.name or "", fr.response)
        return self.apply_response_hints(fr)

    def apply_response_hints(self, response: types.FunctionResponse) -> types.FunctionResponse:
        # scheduling hint for non-blocking tools, resolver drops it where unsupported
        if response is None or self.config is None:
            return response
        if not hasattr(self.config, "scheduling_for_tool"):
            return response
        scheduling = self.config.scheduling_for_tool(getattr(response, "name", "") or "")
        if scheduling:
            try:
                response.scheduling = types.FunctionResponseScheduling[scheduling]
            except KeyError:
                logger.warning(f"unknown scheduling '{scheduling}' for {response.name}, ignoring")
        return response

    async def _dispatch(self, function_call) -> types.FunctionResponse:
        name = function_call.name
        args = dict(function_call.args) if function_call.args else {}

        # meta tools: search the catalog or dispatch a real tool by name
        if self.meta_router is not None and name in ("searchTools", "executeTool"):
            return await self._handle_meta(function_call, name, args)

        # Emotion functions return FunctionResponse directly
        if name in ("emotion", "stopAnimation"):
            try:
                return await handle_emotion_function_call(function_call)
            except Exception as e:
                logger.error(f"Emotion tool failed: {e}")
                return types.FunctionResponse(
                    id=function_call.id,
                    name=name,
                    response={"result": "error", "message": str(e)},
                )

        # General dispatch -- try each registered tool module
        try:
            result = None
            for tool in self._tools:
                result = await tool.handle(name, args)
                if result is not None:
                    break
            if result is None:
                result = {"result": "error", "message": f"unknown function: {name}"}
        except Exception as e:
            logger.error(f"Tool {name} failed: {e}")
            result = {"result": "error", "message": str(e)}

        return types.FunctionResponse(
            id=function_call.id,
            name=name,
            response=result if result else {"result": "ok"},
        )

    async def _handle_meta(self, function_call, name, args) -> types.FunctionResponse:
        def resp(payload):
            return types.FunctionResponse(id=function_call.id, name=name, response=payload)

        if name == "searchTools":
            tools = self.meta_router.search(args.get("query", "") or "")
            out = {"result": "ok", "tools": tools}
            if not tools:
                out["hint"] = "no tools matched, try different keywords"
            return resp(out)

        # executeTool
        tool = (args.get("tool") or "").strip()
        raw = args.get("args_json")
        inner = {}
        if isinstance(raw, dict):
            inner = raw
        elif raw:
            try:
                inner = json.loads(raw)
            except (TypeError, ValueError) as e:
                return resp({"result": "error", "message": f"args_json was not valid json: {e}"})
        if not isinstance(inner, dict):
            inner = {}
        if not tool or not self.meta_router.is_known(tool):
            return resp({"result": "error", "message": f"unknown tool '{tool}', call searchTools first for the exact name"})
        result = await self.handle_by_name(tool, inner)
        return resp(result if result else {"result": "ok"})

    async def handle_by_name(self, name: str, args: dict) -> dict:
        """Dispatch by tool name + args dict, for the local backend and executeTool."""
        return self.result_store.maybe_spill(name, await self._dispatch_by_name(name, args))

    async def _dispatch_by_name(self, name: str, args: dict) -> dict:
        try:
            if name in ("emotion", "stopAnimation"):
                # synthesize a minimal call obj so the existing handler is reused
                fake_call = types.FunctionCall(id=name, name=name, args=args or {})
                resp = await handle_emotion_function_call(fake_call)
                return dict(resp.response) if resp and resp.response else {"result": "ok"}

            result = None
            for tool in self._tools:
                result = await tool.handle(name, args or {})
                if result is not None:
                    break
            if result is None:
                return {"result": "error", "message": f"unknown function: {name}"}
            return result
        except Exception as e:
            logger.error(f"Tool {name} failed: {e}")
            return {"result": "error", "message": str(e)}
