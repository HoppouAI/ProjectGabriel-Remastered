import json
import logging
import re
import secrets
import time
from datetime import datetime
from pathlib import Path

from google.genai import types

from src.tools._base import BaseTool, register_tool

logger = logging.getLogger(__name__)

READ_TOOLS = ("readToolResult", "searchToolResult")

_DEFAULTS = {
    "enabled": True,
    "dir": "data/tool_results",
    "max_chars": 8000,
    "preview_chars": 1200,
    "read_chars": 4000,
    "max_read_chars": 12000,
    "keep_hours": 48,
    "max_files": 300,
    "exempt_tools": [],
}


def _settings(config) -> dict:
    raw = (config.get("tool_results", default={}) if config is not None else {}) or {}
    out = dict(_DEFAULTS)
    if isinstance(raw, dict):
        out.update({k: v for k, v in raw.items() if v is not None})
    return out


def _render(result) -> str:
    # top level strings go in raw so page text and lyrics stay readable instead of one escaped json line
    if not isinstance(result, dict):
        return json.dumps(result, indent=2, ensure_ascii=False, default=str)
    parts = []
    for key, val in result.items():
        if isinstance(val, str):
            parts.append(f"## {key}\n{val}")
        else:
            parts.append(f"## {key}\n{json.dumps(val, indent=2, ensure_ascii=False, default=str)}")
    return "\n\n".join(parts)


class ToolResultStore:
    def __init__(self, config):
        self.config = config
        s = _settings(config)
        self.enabled = bool(s["enabled"])
        self.dir = Path(str(s["dir"]))
        self.max_chars = max(500, int(s["max_chars"]))
        self.preview_chars = max(0, int(s["preview_chars"]))
        self.read_chars = max(200, int(s["read_chars"]))
        self.max_read_chars = max(self.read_chars, int(s["max_read_chars"]))
        self.keep_hours = float(s["keep_hours"])
        self.max_files = int(s["max_files"])
        self.exempt = set(s["exempt_tools"] or []) | set(READ_TOOLS)
        self._pruned_at = 0.0

    def maybe_spill(self, name: str, result):
        """Swap a too-big tool result for a short pointer to a file holding the full thing."""
        if not self.enabled or name in self.exempt or not isinstance(result, dict):
            return result
        try:
            size = len(json.dumps(result, ensure_ascii=False, default=str))
        except Exception:
            return result
        if size <= self.max_chars:
            return result
        text = _render(result)
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
            safe = re.sub(r"[^A-Za-z0-9_-]", "", name)[:40] or "tool"
            fname = f"{datetime.now():%Y%m%d_%H%M%S}_{safe}_{secrets.token_hex(3)}.txt"
            (self.dir / fname).write_text(text, encoding="utf-8")
        except Exception as e:
            logger.warning(f"could not save big {name} result to a file, sending it inline: {e}")
            return result
        self._prune()
        logger.info(f"{name} result was {size} chars, saved to {self.dir / fname}")
        out = {
            "result": result.get("result", "ok"),
            "saved_to_file": fname,
            "total_chars": len(text),
            "preview": text[: self.preview_chars],
            "note": (
                "the full result was too big to send so it was saved to a file. the preview is the start of it. "
                "call readToolResult with this file to read more, or searchToolResult to find a specific part."
            ),
        }
        if isinstance(result.get("message"), str) and len(result["message"]) < 300:
            out["message"] = result["message"]
        return out

    def _path(self, fname: str):
        # only bare names inside our own folder, no paths from the model
        name = Path(str(fname or "")).name
        if not name:
            return None
        p = self.dir / name
        return p if p.is_file() else None

    def read(self, fname: str, offset=0, length=None) -> dict:
        p = self._path(fname)
        if p is None:
            return {"result": "error", "message": f"no saved tool result named '{fname}'"}
        text = p.read_text(encoding="utf-8", errors="replace")
        try:
            offset = max(0, int(offset or 0))
        except (TypeError, ValueError):
            offset = 0
        try:
            length = int(length) if length else self.read_chars
        except (TypeError, ValueError):
            length = self.read_chars
        length = max(100, min(length, self.max_read_chars))
        chunk = text[offset: offset + length]
        end = offset + len(chunk)
        out = {"result": "ok", "file": p.name, "offset": offset, "total_chars": len(text), "content": chunk}
        if end < len(text):
            out["next_offset"] = end
        else:
            out["done"] = True
        return out

    def search(self, fname: str, query: str, context=300, max_hits=8) -> dict:
        p = self._path(fname)
        if p is None:
            return {"result": "error", "message": f"no saved tool result named '{fname}'"}
        q = (query or "").strip()
        if not q:
            return {"result": "error", "message": "query is required"}
        text = p.read_text(encoding="utf-8", errors="replace")
        hits = []
        for m in re.finditer(re.escape(q), text, re.IGNORECASE):
            a = max(0, m.start() - context)
            hits.append({"offset": a, "snippet": text[a: m.end() + context]})
            if len(hits) >= max_hits:
                break
        out = {"result": "ok", "file": p.name, "matches": len(hits), "hits": hits}
        if not hits:
            out["note"] = "no matches, try a shorter or different word"
        return out

    def _prune(self):
        now = time.time()
        if now - self._pruned_at < 60:
            return
        self._pruned_at = now
        try:
            files = sorted(self.dir.glob("*.txt"), key=lambda f: f.stat().st_mtime)
            cutoff = now - self.keep_hours * 3600 if self.keep_hours > 0 else None
            excess = len(files) - self.max_files if self.max_files > 0 else 0
            for i, f in enumerate(files):
                if i < excess or (cutoff is not None and f.stat().st_mtime < cutoff):
                    f.unlink(missing_ok=True)
        except Exception as e:
            logger.debug(f"tool result prune failed: {e}")


@register_tool
class ToolResultTools(BaseTool):
    tool_key = "tool_results"

    def declarations(self, config=None):
        if not _settings(config)["enabled"]:
            return []
        return [
            types.FunctionDeclaration(
                name="readToolResult",
                description=(
                    "Read part of a big tool result that got saved to a file instead of being sent to you in full.\n"
                    "**Invocation Condition:** Call when a tool response has saved_to_file and you need more than its preview. "
                    "Pass next_offset from the previous read to keep going."
                ),
                parameters={
                    "type": "OBJECT",
                    "properties": {
                        "file": {"type": "STRING", "description": "the saved_to_file name from the tool response"},
                        "offset": {"type": "INTEGER", "description": "character offset to start at, 0 for the beginning"},
                        "length": {"type": "INTEGER", "description": "how many characters to read, leave out for the default"},
                    },
                    "required": ["file"],
                },
            ),
            types.FunctionDeclaration(
                name="searchToolResult",
                description=(
                    "Find text inside a big tool result that got saved to a file. Returns matching snippets with offsets.\n"
                    "**Invocation Condition:** Call when you need one specific thing out of a saved tool result, cheaper than reading it all."
                ),
                parameters={
                    "type": "OBJECT",
                    "properties": {
                        "file": {"type": "STRING", "description": "the saved_to_file name from the tool response"},
                        "query": {"type": "STRING", "description": "word or phrase to look for, case insensitive"},
                    },
                    "required": ["file", "query"],
                },
            ),
        ]

    async def handle(self, name, args):
        if name not in READ_TOOLS:
            return None
        store = getattr(self.handler, "result_store", None)
        if store is None:
            return {"result": "error", "message": "saved tool results are turned off"}
        if name == "readToolResult":
            return store.read(args.get("file", ""), args.get("offset", 0), args.get("length"))
        return store.search(args.get("file", ""), args.get("query", ""))
