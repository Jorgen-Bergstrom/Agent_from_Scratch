#!/usr/bin/env python3
"""Sync tool_calling_agent_from_scratch.md to the Hugo website.

The draft in this repository is the master copy. The website post is
generated; edit tool_calling_agent_from_scratch.md and re-run this script
instead of editing the website copy directly.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE = REPO_ROOT / "tool_calling_agent_from_scratch.md"
DEFAULT_TARGET = (
    REPO_ROOT.parent
    / "Website"
    / "content"
    / "posts"
    / "tool_calling_agent_from_scratch.md"
)

AUTHOR = "Jorgen Bergstrom"
DEFAULT_CATEGORIES = ["Local LLM"]
EASTERN = ZoneInfo("America/New_York")

TAG_NAMES = {
    "ai": "AI",
    "agents": "Agents",
    "llm": "LLM",
    "python": "Python",
    "llama.cpp": "llama.cpp",
    "local-llm": "Local LLM",
}

FRONT_MATTER_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*\r?\n", re.DOTALL)


def parse_scalar(raw: str):
    raw = raw.strip()
    if not raw:
        return ""
    if raw.startswith('"') and raw.endswith('"'):
        return json.loads(raw)
    if raw.startswith("'") and raw.endswith("'"):
        return raw[1:-1].replace("''", "'")
    if raw.startswith("[") and raw.endswith("]"):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return ast.literal_eval(raw)
    if raw.lower() in {"true", "false"}:
        return raw.lower() == "true"
    return raw


def parse_front_matter(text: str) -> tuple[dict[str, object], str]:
    match = FRONT_MATTER_RE.match(text)
    if not match:
        raise ValueError("missing YAML front matter delimited by ---")

    metadata: dict[str, object] = {}
    for line in match.group(1).splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if ":" not in line:
            raise ValueError(f"unsupported front matter line: {line!r}")
        key, raw_value = line.split(":", 1)
        metadata[key.strip()] = parse_scalar(raw_value)

    body = text[match.end() :]
    return metadata, body


def quote(value: object) -> str:
    text = str(value).replace("'", "''")
    return f"'{text}'"


def format_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list):
        return "[" + ", ".join(quote(item) for item in value) + "]"
    if isinstance(value, (int, float)):
        return str(value)
    return quote(value)


def hugo_date(value: object) -> str:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, date):
        parsed = datetime(value.year, value.month, value.day)
    else:
        raw = str(value)
        if len(raw) == 10:
            d = date.fromisoformat(raw)
            parsed = datetime(d.year, d.month, d.day)
        else:
            parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))

    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=EASTERN)
    return parsed.isoformat()


def normalize_tag(tag: object) -> str:
    raw = str(tag).strip()
    if raw.lower() in TAG_NAMES:
        return TAG_NAMES[raw.lower()]
    if raw == raw.lower() and "-" in raw:
        return " ".join(part.capitalize() for part in raw.split("-"))
    return raw


def strip_leading_h1(body: str) -> str:
    """Remove the Markdown H1; Hugo renders the title from front matter."""
    return re.sub(r"\A\s*#[ \t]+.*(?:\r?\n)+", "", body, count=1)


def build_post(source_text: str) -> str:
    metadata, body = parse_front_matter(source_text)

    title = metadata.get("title")
    if not title:
        raise ValueError("front matter is missing 'title'")
    if "date" not in metadata:
        raise ValueError("front matter is missing 'date'")

    tags = metadata.get("tags", [])
    if isinstance(tags, str):
        tags = [tags]
    tags = [normalize_tag(tag) for tag in tags]

    categories = metadata.get("categories") or DEFAULT_CATEGORIES
    if isinstance(categories, str):
        categories = [categories]

    fields: list[tuple[str, object]] = [
        ("date", hugo_date(metadata["date"])),
        ("draft", metadata.get("draft", True)),
        ("title", title),
    ]
    if metadata.get("description"):
        fields.append(("description", metadata["description"]))
    fields.append(("author", metadata.get("author", AUTHOR)))
    fields.append(("tags", tags))
    fields.append(("categories", categories))

    # Pass through optional website publishing metadata if present in the master.
    for key in ("bluesky", "bluesky_image", "images", "series", "part", "slug"):
        if key in metadata:
            fields.append((key, metadata[key]))

    front_matter = "\n".join(f"{key}: {format_value(value)}" for key, value in fields)
    body = strip_leading_h1(body).lstrip("\r\n").rstrip()
    return f"---\n{front_matter}\n---\n\n{body}\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help=f"master draft (default: {DEFAULT_SOURCE})")
    parser.add_argument("--target", type=Path, default=DEFAULT_TARGET, help=f"website post (default: {DEFAULT_TARGET})")
    parser.add_argument("--dry-run", action="store_true", help="report what would change without writing")
    parser.add_argument("--check", action="store_true", help="exit non-zero if the website copy is out of sync")
    args = parser.parse_args()

    try:
        source_text = args.source.read_text(encoding="utf-8")
        generated = build_post(source_text)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    current = args.target.read_text(encoding="utf-8") if args.target.exists() else None
    in_sync = current == generated

    if args.check:
        if in_sync:
            print(f"Up to date: {args.target}")
            return 0
        print(f"Out of sync: {args.target}", file=sys.stderr)
        return 1

    if args.dry_run:
        if in_sync:
            print(f"Up to date: {args.target}")
        else:
            print(f"Would update: {args.target}")
        return 0

    if in_sync:
        print(f"Already up to date: {args.target}")
        return 0

    args.target.parent.mkdir(parents=True, exist_ok=True)
    args.target.write_text(generated, encoding="utf-8")
    print(f"Synced {args.source} -> {args.target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
