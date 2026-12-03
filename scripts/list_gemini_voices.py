"""Lists the preset voices gemini-4-live can use, run with --search, --gender or --mine to filter."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import src  # noqa: F401
from google import genai

from src.config import Config


def main():
    ap = argparse.ArgumentParser(description="list Gemini Live preset voices")
    ap.add_argument("--search", help="free text search, like 'deep' or 'cheerful'")
    ap.add_argument("--gender", help="female, male or neutral")
    ap.add_argument("--language", help="language code like en-US")
    ap.add_argument("--mine", action="store_true", help="only your replicated voices")
    ap.add_argument("--limit", type=int, default=200)
    args = ap.parse_args()

    config = Config()
    if not config.api_key:
        print("No Gemini API key found. Put it in config/secrets.yml first.")
        return 1

    client = genai.Client(api_key=config.api_key)
    query = {"page_size": min(args.limit, 1000), "type_": ["replicated"] if args.mine else ["prebuilt"]}
    if args.search:
        query["search"] = args.search
    if args.gender:
        query["gender"] = [args.gender]
    if args.language:
        query["language_code"] = [args.language]

    shown = 0
    token = None
    while shown < args.limit:
        if token:
            query["page_token"] = token
        page = client.voices.list(**query)
        for v in page.voices or []:
            name = v.id or v.key or v.display_name
            bits = [b for b in (v.gender, v.accent, v.language_code) if b]
            line = f"{name:<28} {' / '.join(bits)}"
            if v.description:
                line += f"  {v.description[:70]}"
            print(line)
            shown += 1
            if shown >= args.limit:
                break
        token = page.next_page_token
        if not token:
            break

    if not shown:
        print("No voices matched.")
    else:
        print(f"\n{shown} voices. Put the name from the first column in config/gemini.yml as the voice setting.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
