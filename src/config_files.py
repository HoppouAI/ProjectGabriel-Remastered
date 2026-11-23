"""Split config files: documented defaults in config/defaults, the user's own changes in config/*.yml."""
import copy
import logging
import re
from pathlib import Path

import yaml

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
DEFAULTS_DIR = CONFIG_DIR / "defaults"
LEGACY_FILE = ROOT / "config.yml"
LEGACY_BACKUP = ROOT / "config.yml.bak"
SECRETS = "secrets"

# file name -> top level sections it holds, order is the order they get written in
GROUPS = {
    "gabriel": ["app_name", "backend", "privacy", "logging", "plugins"],
    "gemini": ["gemini"],
    "local": ["local"],
    "voice": ["tts", "audio"],
    "vrchat": ["vrchat", "vrchat_api", "social"],
    "body": ["motion", "emotions", "face_tracker", "wanderer", "yolo"],
    "vision": ["vision"],
    "memory": ["memory", "mind"],
    "extras": ["music", "music_gen", "obs", "web_search", "tool_results", "discord_bot"],
}
# sections nobody has claimed yet (eg a newer setting) land here
FALLBACK_GROUP = "extras"

SECRET_PATHS = [
    ("gemini", "api_key"),
    ("gemini", "backup_keys"),
    ("local", "llm", "api_key"),
    ("tts", "hoppou", "api_key"),
    ("tts", "chirp3_hd", "api_key"),
    ("tts", "chirp3_hd", "backup_keys"),
    ("vrchat_api", "username"),
    ("vrchat_api", "password"),
    ("vrchat_api", "totp_secret"),
    ("memory", "mongo_uri"),
    ("web_search", "jina_api_key"),
    ("social", "api_key"),
    ("social", "password"),
]
# plugin settings named like this also count as secrets
_PLUGIN_SECRET_RE = re.compile(r"(api_?key|password|passwd|token|secret|webhook|cookie)", re.IGNORECASE)

_USER_HEADER = "# your changes only. every option and what it does is in config/defaults/{name}.yml\n"
_SECRETS_HEADER = "# api keys, passwords and logins. keep this file private, its gitignored\n"


def group_of(section: str) -> str:
    for name, sections in GROUPS.items():
        if section in sections:
            return name
    return FALLBACK_GROUP


def user_files() -> list[Path]:
    return [CONFIG_DIR / f"{n}.yml" for n in list(GROUPS) + [SECRETS]]


def has_user_config() -> bool:
    return any(p.exists() for p in user_files())


def deep_merge(base: dict, over: dict) -> dict:
    """Merge over into base in place, dicts recurse, everything else replaces."""
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_merge(base[k], v)
        else:
            base[k] = copy.deepcopy(v)
    return base


def _read(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise RuntimeError(f"{path} has a typo in it and could not be read: {e}") from e
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise RuntimeError(f"{path} should be a list of settings, not a single value")
    return data


def load_defaults() -> dict:
    data: dict = {}
    for name in list(GROUPS) + [SECRETS]:
        deep_merge(data, _read(DEFAULTS_DIR / f"{name}.yml"))
    return data


def load_user() -> dict:
    data: dict = {}
    for name in GROUPS:
        deep_merge(data, _read(CONFIG_DIR / f"{name}.yml"))
    deep_merge(data, _read(CONFIG_DIR / f"{SECRETS}.yml"))
    return data


def load_config_data(migrate: bool = True) -> dict:
    """Defaults, then the user's files, then secrets. Same dict shape the old single config.yml had."""
    if migrate:
        migrate_legacy()
    if not has_user_config() and LEGACY_FILE.exists():
        # migration was skipped or failed, still run off the old file
        return deep_merge(load_defaults(), _read(LEGACY_FILE))
    return deep_merge(load_defaults(), load_user())


def _is_secret(path: tuple) -> bool:
    if path in SECRET_PATHS:
        return True
    return len(path) >= 3 and path[0] == "plugins" and bool(_PLUGIN_SECRET_RE.search(str(path[-1])))


def diff_from_defaults(data: dict, defaults: dict) -> dict:
    """Only the values that differ from the defaults, nested the same way."""
    out = {}
    for k, v in (data or {}).items():
        if isinstance(v, dict) and isinstance(defaults.get(k), dict):
            sub = diff_from_defaults(v, defaults[k])
            if sub:
                out[k] = sub
        elif k not in defaults or defaults[k] != v:
            out[k] = copy.deepcopy(v)
    return out


def _pull_secrets(data: dict, path=()) -> dict:
    """Move secret values out of data into their own nested dict."""
    found = {}
    for k in list(data.keys()):
        p = path + (k,)
        v = data[k]
        if _is_secret(p):
            found[k] = data.pop(k)
        elif isinstance(v, dict):
            sub = _pull_secrets(v, p)
            if sub:
                found[k] = sub
                if not v:
                    data.pop(k)
    return found


def split_for_files(changes: dict) -> dict:
    """{file name: dict} for a dict of the user's changes, secrets pulled into their own file."""
    changes = copy.deepcopy(changes)
    secrets = _pull_secrets(changes)
    files: dict = {}
    for section, value in changes.items():
        files.setdefault(group_of(section), {})[section] = value
    if secrets:
        files[SECRETS] = secrets
    return files


def _ordered(name: str, data: dict) -> dict:
    if name == SECRETS:
        order = [s for group in GROUPS.values() for s in group if s != "plugins"] + ["plugins"]
    else:
        order = GROUPS.get(name, [])
    keys = [k for k in order if k in data] + [k for k in data if k not in order]
    return {k: data[k] for k in keys}


def write_user_config(full: dict) -> list[Path]:
    """Save a full config dict as the user's split files, only what differs from the defaults."""
    files = split_for_files(diff_from_defaults(full, load_defaults()))
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    written = []
    for name in list(GROUPS) + [SECRETS]:
        path = CONFIG_DIR / f"{name}.yml"
        data = files.get(name)
        if not data:
            if path.exists() and name != SECRETS:
                path.unlink()
            continue
        header = _SECRETS_HEADER if name == SECRETS else _USER_HEADER.format(name=name)
        body = yaml.safe_dump(_ordered(name, data), sort_keys=False, allow_unicode=True, default_flow_style=False)
        path.write_text(header + body, encoding="utf-8")
        written.append(path)
    return written


def migrate_legacy() -> bool:
    """Split an old single config.yml into the new files once, keeping it as config.yml.bak."""
    if not LEGACY_FILE.exists() or has_user_config():
        return False
    if not DEFAULTS_DIR.exists():
        logger.warning("config/defaults is missing, cant split config.yml yet")
        return False
    try:
        old = _read(LEGACY_FILE)
        written = write_user_config(deep_merge(load_defaults(), old))
        if LEGACY_BACKUP.exists():
            LEGACY_BACKUP.unlink()
        LEGACY_FILE.rename(LEGACY_BACKUP)
    except Exception as e:
        logger.error(f"could not split config.yml into the new config files: {e}")
        return False
    names = ", ".join(p.name for p in written) or "nothing, everything was default"
    logger.warning(f"split your config.yml into config/ ({names}). the old file is kept as config.yml.bak")
    return True
