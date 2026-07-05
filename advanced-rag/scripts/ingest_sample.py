"""Ingest the bundled sample documents through the running API.

Usage:
    python scripts/ingest_sample.py [--api http://localhost:8000]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

FRONT_MATTER = re.compile(r"\A---\n(.*?)\n---\n", re.DOTALL)


def parse_front_matter(text: str) -> tuple[dict, str]:
    match = FRONT_MATTER.match(text)
    if not match:
        return {}, text
    metadata = {}
    for line in match.group(1).splitlines():
        if ":" in line:
            key, _, value = line.partition(":")
            metadata[key.strip()] = value.strip()
    return metadata, text[match.end() :]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://localhost:8000")
    parser.add_argument(
        "--docs", default=str(Path(__file__).resolve().parent.parent / "data" / "sample_docs")
    )
    args = parser.parse_args()

    documents = []
    for path in sorted(Path(args.docs).glob("*.md")):
        metadata, content = parse_front_matter(path.read_text(encoding="utf-8"))
        metadata.setdefault("source", path.name)
        documents.append({"content": content.strip(), "metadata": metadata})

    if not documents:
        print(f"no .md documents found in {args.docs}", file=sys.stderr)
        return 1

    request = urllib.request.Request(
        f"{args.api}/api/ingest",
        data=json.dumps({"documents": documents}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        print(json.dumps(json.load(response), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
