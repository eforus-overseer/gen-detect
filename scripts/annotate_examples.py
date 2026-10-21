#!/usr/bin/env python3
"""Run the Jev detector on a folder of images and produce annotated snapshots + a markdown doc.

For each image: calls the Rust `detect` binary (Mode 1), draws the verdict + confidence (and the
Jev Box artifact region, when the verdict isn't authentic) onto a copy, and writes a markdown page
embedding the annotated images grouped by correct/incorrect. Ground truth is inferred from the
filename where possible (Gemini/ChatGPT -> generated; WhatsApp/all-digits -> authentic).

Runs sequentially by default so it adds minimal load to any eval batch sharing the OpenRouter account.

Usage: python3 scripts/annotate_examples.py --src /path/to/images --out docs/examples
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from binary_eval import require_openrouter_key

from PIL import Image, ImageDraw, ImageFont

EXTS = {".jpg", ".jpeg", ".png", ".webp"}
GEN, AUTH = "generated", "authentic"


def infer_truth(name: str) -> str | None:
    """Only the AI-tool export filenames reliably indicate ground truth (generated).
    'WhatsApp Image' / numeric / drive-id names say nothing about the *content*
    (an AI image is often shared over WhatsApp), so they're left unknown."""
    low = name.lower()
    if "gemini_generated" in low or low.startswith("chatgpt image") or "dalle" in low:
        return GEN
    return None  # unknown — verdict shown, not graded, until the user confirms labels


def detect(binary: str, image: Path) -> dict | None:
    out = subprocess.run([binary, "detect", str(image), "--mode", "1"],
                         capture_output=True, text=True, timeout=240)
    if out.returncode != 0:
        print(f"  ! {image.name}: {out.stderr.strip()[:120]}", file=sys.stderr)
        return None
    try:
        return json.loads(out.stdout)
    except json.JSONDecodeError:
        return None


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in ("/System/Library/Fonts/Supplemental/Arial Bold.ttf",
              "/System/Library/Fonts/Helvetica.ttc"):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                pass
    return ImageFont.load_default()


def annotate(src: Path, det: dict, out_path: Path) -> None:
    """Draw verdict banner + artifact box onto a copy of the image."""
    img = Image.open(src).convert("RGB")
    w, h = img.size
    draw = ImageDraw.Draw(img)
    gen = not det["is_negative"]
    accent = (59, 130, 246) if gen else (62, 207, 142)  # blue box / green authentic
    verdict = str(det["verdict"]).replace("_", " ")
    conf = det.get("confidence")
    label = f"{verdict}  {conf * 100:.0f}%" if conf is not None else verdict

    # artifact box (fractions of the original image), only when shown
    if det.get("show_box") and det.get("artifact_box"):
        b = det["artifact_box"]
        rect = [b["left"] * w, b["top"] * h, b["right"] * w, b["bottom"] * h]
        lw = max(3, w // 300)
        draw.rectangle(rect, outline=accent, width=lw)
        bc = det.get("box_confidence")
        tag = f"artifact · {bc * 100:.0f}%" if bc is not None else "artifact"
        tf = font(max(14, w // 55))
        tb = draw.textbbox((0, 0), tag, font=tf)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = max(0, rect[1] - th - 6)
        draw.rectangle([rect[0], ty, rect[0] + tw + 10, ty + th + 6], fill=accent)
        draw.text((rect[0] + 5, ty + 2), tag, fill=(255, 255, 255), font=tf)

    # verdict banner (top-left)
    bf = font(max(18, w // 32))
    bb = draw.textbbox((0, 0), label, font=bf)
    bw, bh = bb[2] - bb[0], bb[3] - bb[1]
    draw.rectangle([0, 0, bw + 24, bh + 18], fill=accent)
    draw.text((12, 7), label, fill=(255, 255, 255), font=bf)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.thumbnail((900, 900))  # keep the doc light
    img.save(out_path, "JPEG", quality=85)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--out", default=Path("docs/examples"), type=Path)
    ap.add_argument("--bin", default="target/release/jev-gen-detect")
    args = ap.parse_args()

    binary = str(Path(args.bin).resolve())
    if not Path(binary).exists():
        sys.exit(f"detect binary not found at {binary} (run `cargo build --release`)")
    require_openrouter_key()

    images = sorted(p for p in args.src.iterdir() if p.suffix.lower() in EXTS)
    if not images:
        sys.exit(f"no images in {args.src}")
    img_dir = args.out / "img"
    rows, correct, total_known = [], 0, 0
    print(f"annotating {len(images)} images from {args.src} ...", flush=True)
    for src in images:
        det = detect(binary, src)
        if det is None:
            continue
        truth = infer_truth(src.name)
        verdict = AUTH if det["is_negative"] else GEN
        ok = (truth == verdict) if truth else None
        if truth:
            total_known += 1
            correct += int(ok)
        out_img = img_dir / (re.sub(r"[^A-Za-z0-9._-]", "_", src.stem) + ".jpg")
        annotate(src, det, out_img)
        rows.append({"name": src.name, "img": out_img.relative_to(args.out).as_posix(),
                     "verdict": verdict, "conf": det.get("confidence"), "truth": truth,
                     "ok": ok, "box": det.get("artifact_box") if det.get("show_box") else None})
        flag = "ok" if ok else ("MISS" if ok is False else "?")
        print(f"  {flag:4} {verdict:9} {src.name}", flush=True)

    write_doc(args.out, rows, correct, total_known)
    print(f"\nwrote {args.out / 'README.md'} ({correct}/{total_known} known-truth correct)")


def write_doc(out: Path, rows: list[dict], correct: int, total_known: int) -> None:
    def card(r: dict) -> str:
        c = f"{r['conf'] * 100:.0f}%" if r["conf"] is not None else "n/a"
        truth = r["truth"] or "unknown"
        box = ""
        if r["box"]:
            b = r["box"]
            box = (f"<br>box: L{b['left']:.2f} T{b['top']:.2f} "
                   f"R{b['right']:.2f} B{b['bottom']:.2f}")
        return (f"### {r['name']}\n\n"
                f"![{r['name']}]({r['img']})\n\n"
                f"**verdict: {r['verdict']}** ({c} confidence) · ground truth: {truth}{box}\n")

    correct_rows = [r for r in rows if r["ok"] is True]
    miss_rows = [r for r in rows if r["ok"] is False]
    unknown_rows = [r for r in rows if r["ok"] is None]

    s = ["# Jev detector — worked examples\n",
         "Mode 1 (generated vs authentic) on a mixed folder of real photos and AI images "
         "(Gemini, ChatGPT/DALL-E). The blue box is Jev Box marking the most telling artifact "
         "region; it's drawn only when the verdict isn't authentic. Ground truth is inferred "
         "from filenames where possible.\n",
         f"**Correctly detected (known ground truth): {correct}/{total_known}.**\n",
         "> Images here may include personal photos; this folder is gitignored and not part of "
         "the public repo.\n",
         "\n## Correctly detected\n"]
    s += [card(r) for r in correct_rows]
    if miss_rows:
        s.append("\n## Misclassified\n")
        s += [card(r) for r in miss_rows]
    if unknown_rows:
        s.append("\n## Unknown ground truth (verdict shown, not graded)\n")
        s += [card(r) for r in unknown_rows]
    (out).mkdir(parents=True, exist_ok=True)
    (out / "README.md").write_text("\n".join(s))


if __name__ == "__main__":
    main()
