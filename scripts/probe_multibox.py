#!/usr/bin/env python3
"""Probe: does Jev return distinct boxes when asked several box questions in one request?

Sends one Decisions request per image with the verdict choice plus FOUR box questions:
one generic "most telling artifact" and three typed (hands, text, texture/geometry). Prints
each returned box + confidence so we can see whether they land in different places.

Usage: python3 -I scripts/probe_multibox.py <image.png> [<image2.png> ...]
"""
from __future__ import annotations

import base64
import json
import sys
import urllib.request
from pathlib import Path


def api_key() -> str:
    for line in Path(".env").read_text().splitlines():
        if line.startswith("OPENROUTER_API_KEY="):
            return line.split("=", 1)[1].strip()
    sys.exit("OPENROUTER_API_KEY not in .env")


BOX_QS = {
    "artifact":       "the region with the most visible AI generation artifact",
    "artifact_hands": "the region showing malformed or distorted hands, fingers, or limbs",
    "artifact_text":  "the region showing garbled, warped, or nonsensical text or logos",
    "artifact_tex":   "the region showing unnatural texture, lighting, or warped geometry",
}


def probe(img: Path, key: str) -> None:
    raw = img.read_bytes()
    mime = "image/png" if raw[:8] == b"\x89PNG\r\n\x1a\n" else "image/jpeg"
    data_url = f"data:{mime};base64," + base64.b64encode(raw).decode()
    body = {
        "model": "~typesafe/jev-latest",
        "state": ["Image under review:", {"type": "image_url", "image_url": {"url": data_url}}],
        "questions": {
            "verdict": {
                "type": "choice",
                "instructions": "Is this image a real photograph/artwork or AI-generated?",
                "criteria": {
                    "authentic": "a real photograph or human-made image, not AI-generated",
                    "generated": "produced or altered by an AI image generator",
                },
            },
            **{k: {"type": "box", "instructions": v} for k, v in BOX_QS.items()},
        },
    }
    req = urllib.request.Request(
        "https://openrouter.ai/api/alpha/decisions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        resp = json.load(r)
    ans = resp.get("answers", {})
    v = ans.get("verdict", {})
    print(f"\n=== {img.name} ===")
    print(f"  verdict: {v.get('choice')}  conf {v.get('confidence')}")
    for k in BOX_QS:
        b = ans.get(k, {})
        box = b.get("box", {})
        if box:
            print(f"  {k:16} L{box['left']:.2f} T{box['top']:.2f} "
                  f"R{box['right']:.2f} B{box['bottom']:.2f}  conf {b.get('confidence')}")
        else:
            print(f"  {k:16} (no box)")


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    key = api_key()
    for p in sys.argv[1:]:
        probe(Path(p), key)


if __name__ == "__main__":
    main()
