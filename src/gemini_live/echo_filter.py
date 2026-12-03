"""Catches mic transcripts that are really the model's own words coming back from the server."""

import re
from difflib import SequenceMatcher

_TAG = re.compile(r"\[[^\]]*\]")
_NON_WORD = re.compile(r"[^a-z0-9 ]+")
_SPACES = re.compile(r"\s+")

MIN_ECHO_CHARS = 12
# people quote his catchphrases back at him, so a short phrase inside his line isnt enough
MIN_SUBSTRING_CHARS = 25
MATCH_RATIO = 0.85


def _norm(text: str) -> str:
    text = _TAG.sub(" ", (text or "").lower())
    text = _NON_WORD.sub(" ", text)
    return _SPACES.sub(" ", text).strip()


def is_tag_only(text: str) -> bool:
    stripped = (text or "").strip()
    return bool(stripped) and bool(_TAG.search(stripped)) and not _norm(stripped)


def _prefix_ratio(user: str, line: str) -> float:
    return SequenceMatcher(None, user, line[: len(user) + 8]).ratio()


def could_be_echo(text: str, recent_lines, model_recent: bool) -> bool:
    """True while the transcript so far still reads like the start of a recent model line."""
    if is_tag_only(text):
        return model_recent
    user = _norm(text)
    if not user:
        return False
    for line in recent_lines:
        norm_line = _norm(line)
        if norm_line.startswith(user) or _prefix_ratio(user, norm_line) >= MATCH_RATIO:
            return True
    return False


def is_echo(text: str, recent_lines, model_recent: bool) -> bool:
    """Final call once the utterance is done, short partial matches dont count."""
    if is_tag_only(text):
        return model_recent
    user = _norm(text)
    if len(user) < MIN_ECHO_CHARS:
        return False
    for line in recent_lines:
        norm_line = _norm(line)
        if (len(user) >= MIN_SUBSTRING_CHARS and user in norm_line) or SequenceMatcher(None, user, norm_line).ratio() >= MATCH_RATIO:
            return True
        if _prefix_ratio(user, norm_line) >= MATCH_RATIO and len(user) >= len(norm_line) * 0.5:
            return True
    return False
