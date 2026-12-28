#!/usr/bin/env python3
"""Face-modification detection on the Face-swap deepfakes (Hemg) benchmark set.

The main Mode 1 detector asks whether an image "was created or altered by an AI image
generator". Face swaps keep most of the photo real and change only a face, and every model
scores poorly on Hemg with that question. This script asks a different question, with
decision states about the faces themselves, and offers several input methods.

It scores exactly the 1,000 Hemg images of the published benchmark (the images listed in
runs/cmp-deepfake-faces-luna/results.jsonl, which scripts/luna_mode1.py selected with
binary_eval.balance(target=1000, seed=7)), so results compare image by image with the
baseline runs.

Providers (same request shapes as src/jev.rs):
  gpt-6-luna                      OpenAI  POST https://api.openai.com/v1/decisions   (OPENAI_API_KEY)
  google/gemini-decision-1, ...   OpenRouter POST https://openrouter.ai/api/alpha/decisions (OPENROUTER_API_KEY)

Cost guard: every call's cost is added to face-mod/results/spend_ledger.jsonl, and a run
refuses to start if the ledger total plus the run's worst-case estimate exceeds --budget
(default 1.40 USD across all runs).

Examples:
  python face-mod/detect_face_mod.py --model gpt-6-luna --method forensic --states binary --pilot 100 --dry-run
  python face-mod/detect_face_mod.py --model gpt-6-luna --method forensic --states binary --pilot 100
  python face-mod/detect_face_mod.py --model gpt-6-luna --method forensic --states binary
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageFilter, ImageOps

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
BASELINE = REPO / "runs" / "cmp-deepfake-faces-luna" / "results.jsonl"
LEDGER = HERE / "results" / "spend_ledger.jsonl"

OPENAI_URL = "https://api.openai.com/v1/decisions"
OPENROUTER_URL = "https://openrouter.ai/api/alpha/decisions"
MIN_SIDE = 280  # Decisions API floor used by src/image_prep.rs

# Worst-case USD per call, used only for the pre-run budget check. Measured values are
# written to the ledger after each call.
WORST_CASE_PER_CALL = {
    "gpt-6-luna": 0.0002,
    "google/gemini-decision-1": 0.001,
    "google/gemini-decision-2": 0.0005,
    "perplexity/pplx-decider-v1.2": 0.0001,
    "cloudflare/clef": 0.0002,
    "liquid/d1-ultra": 0.0001,
    "microsoft/microsoft-decision-1.1": 0.0001,
    "~typesafe/jev-latest": 0.0005,
    "typesafe/jev": 0.0005,
}

# --------------------------------------------------------------------------- prompts

BASELINE_PROMPT = {
    "caption": "Image under review:",
    "instructions": "Was the image under review created or altered by an AI image generator, or is it authentic?",
    "states": {
        "generated": "Fully or partly produced by an AI image generator (diffusion model, GAN, Midjourney, DALL-E, Stable Diffusion, or similar), including images where a region was AI-inpainted or AI-edited.",
        "authentic": "Not produced or altered by an AI image generator: a camera photograph or other human-made image, even if resized, cropped, compressed, or conventionally edited.",
    },
    "positive": ["generated"],
    "negative": ["authentic"],
}

FORENSIC_INSTRUCTIONS = (
    "Look only at the faces in the image under review. Has any face been modified: swapped with "
    "another person's face, replaced or re-enacted by a deepfake model, or generated or heavily "
    "retouched by AI? Or is every face an unmodified camera capture? The rest of the photo (background, "
    "body, clothes, other people) may be a completely real photograph even when a face was modified, so "
    "do not judge the image as a whole and do not look for a fully AI-generated scene. Check each face "
    "for: a visible seam, halo, or blur where the face meets the hair, ears, jawline, or neck; skin "
    "texture, sharpness, noise, or colour on the face that does not match the neck, ears, or hands; "
    "lighting or shadows on the face that disagree with the rest of the scene; warped or asymmetric "
    "eyes, teeth, glasses, or face outline; a face that looks pasted on, airbrushed, or oddly smooth. "
    "The images are small and JPEG-compressed, so ordinary blur, low resolution, compression, makeup, "
    "unusual lighting, or an odd expression alone do not mean a face was modified."
)

STATE_SETS = {
    "binary": {
        "authentic_face": "Every face is an unmodified camera capture of a real person, even if blurry, compressed, low resolution, made up, or oddly lit.",
        "face_modified": "At least one face was swapped, replaced, re-enacted, generated, or heavily altered by a deepfake or AI face model, even if the rest of the photo is real.",
    },
    "three": {
        "authentic_face": "Every face is an unmodified camera capture of a real person, even if blurry, compressed, low resolution, made up, or oddly lit.",
        "face_modified": "At least one face was swapped, replaced, re-enacted, generated, or heavily altered by a deepfake or AI face model, even if the rest of the photo is real.",
        "uncertain": "The faces are too small, blurry, or ambiguous to tell whether any face was modified.",
    },
    "four": {
        "authentic_face": "Every face is an unmodified camera capture of a real person, even if blurry, compressed, low resolution, made up, or oddly lit.",
        "face_swap_splice": "At least one face was swapped or spliced onto a real person: a seam, halo, or mismatch in skin texture, colour, sharpness, or lighting around the face, jaw, hairline, ears, or neck.",
        "synthetic_or_retouched_face": "At least one face looks generated, re-enacted, or heavily retouched by a deepfake or AI model: waxy or airbrushed skin, warped eyes, teeth, or outline, without a clear splice seam.",
        "uncertain": "The faces are too small, blurry, or ambiguous to tell whether any face was modified.",
    },
}
# Second prompt variant: short and direct, naming deepfakes without a forensic checklist.
DIRECT_INSTRUCTIONS = (
    "Is this a deepfake image, meaning at least one person's face was swapped, replaced, or altered by "
    "deepfake or AI face manipulation? Or is it a real, unaltered photograph of real people? Answer "
    "deepfake even if most of the picture looks like a normal photo."
)
DIRECT_STATES = {
    "binary": {
        "real": "A real, unaltered photograph: every face is the person's own face as captured by the camera.",
        "deepfake": "A deepfake: at least one face was swapped, replaced, or altered by deepfake or AI face manipulation.",
    },
    "three": {
        "real": "A real, unaltered photograph: every face is the person's own face as captured by the camera.",
        "deepfake": "A deepfake: at least one face was swapped, replaced, or altered by deepfake or AI face manipulation.",
        "uncertain": "Impossible to tell whether any face is a deepfake.",
    },
    "four": {
        "real": "A real, unaltered photograph: every face is the person's own face as captured by the camera.",
        "deepfake": "A deepfake: at least one face was swapped, replaced, or altered by deepfake or AI face manipulation.",
        "ai_generated": "The whole image was generated by an AI image generator rather than photographed.",
        "uncertain": "Impossible to tell whether any face is a deepfake.",
    },
}
PROMPT_SETS = ("forensic", "direct")

POSITIVE_STATES = {"face_modified", "face_swap_splice", "synthetic_or_retouched_face", "deepfake", "ai_generated"}

CAPTIONS = {
    "forensic": "Image under review:",
    "upscale": "Image under review (enlarged):",
    "two_view": "Image under review: the full photo first, then an enlarged view of its central area.",
    "residual": "Image under review: the photo first, then the same photo with fine detail and noise amplified (flat gray means no fine detail).",
}


def prompt_for(method: str, states: str, prompt_set: str = "forensic") -> dict:
    if method == "baseline":
        return BASELINE_PROMPT
    if prompt_set == "direct":
        st = DIRECT_STATES[states]
        return {
            "caption": "Image under review:",
            "instructions": DIRECT_INSTRUCTIONS,
            "states": st,
            "positive": [x for x in st if x in POSITIVE_STATES],
            "negative": [x for x in st if x not in POSITIVE_STATES],
        }
    st = STATE_SETS[states]
    return {
        "caption": CAPTIONS.get(method, "Image under review:"),
        "instructions": FORENSIC_INSTRUCTIONS,
        "states": st,
        "positive": [s for s in st if s in POSITIVE_STATES],
        "negative": [s for s in st if s not in POSITIVE_STATES],
    }


# --------------------------------------------------------------------------- images

def _encode(img: Image.Image) -> tuple[str, str]:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "image/png", base64.b64encode(buf.getvalue()).decode()


def _views_as_jpeg(views: list[tuple[str, str]], quality: int = 92) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    for mime, b64 in views:
        if mime == "image/jpeg":
            out.append((mime, b64))
            continue
        im = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=quality)
        out.append(("image/jpeg", base64.b64encode(buf.getvalue()).decode()))
    return out


def _load(path: str) -> Image.Image:
    img = Image.open(path)
    return ImageOps.exif_transpose(img).convert("RGB")


def _fit_min(img: Image.Image, side: int) -> Image.Image:
    w, h = img.size
    if min(w, h) >= side:
        return img
    s = side / min(w, h)
    return img.resize((max(side, round(w * s)), max(side, round(h * s))), Image.LANCZOS)


def views_for(path: str, method: str, scale: int) -> list[tuple[str, str]]:
    """[(mime, base64)] images for the method. 'baseline' and 'forensic' send the stored JPEG
    bytes unchanged when the image already meets the 280 px floor (as src/image_prep.rs does),
    and otherwise upscale to that floor."""
    raw = Path(path).read_bytes()
    img = _load(path)
    if method in ("baseline", "forensic"):
        if min(img.size) >= MIN_SIDE and raw[:2] == b"\xff\xd8":
            return [("image/jpeg", base64.b64encode(raw).decode())]
        return [_encode(_fit_min(img, MIN_SIDE))]
    base = _fit_min(img, MIN_SIDE)
    w, h = img.size
    if method == "upscale":
        return [_encode(img.resize((w * scale, h * scale), Image.LANCZOS))]
    if method == "two_view":
        cw, ch = int(w * 0.7), int(h * 0.7)
        left, top = (w - cw) // 2, (h - ch) // 2
        crop = img.crop((left, top, left + cw, top + ch)).resize((cw * scale, ch * scale), Image.LANCZOS)
        return [_encode(base), _encode(crop)]
    if method == "residual":
        blur = img.filter(ImageFilter.GaussianBlur(1.2))
        gain = 6
        res = [tuple(max(0, min(255, 128 + gain * (x - y))) for x, y in zip(p, q))
               for p, q in zip(img.getdata(), blur.getdata())]
        r = Image.new("RGB", img.size)
        r.putdata(res)
        r = r.resize((w * scale, h * scale), Image.LANCZOS)
        return [_encode(base), _encode(r)]
    raise SystemExit("unknown method " + method)


METHODS = ["baseline", "forensic", "upscale", "two_view", "residual"]


# --------------------------------------------------------------------------- dataset

# Additional evaluation sets are prepared as manifest.jsonl files under data/<name>/ with at
# least the fields "image" (path) and "truth" ("authentic" or "generated").
DATASETS = {
    "hemg": None,
    "thinothw": REPO / "data" / "thinothw-deepfake-test" / "manifest.jsonl",
    "df40": REPO / "data" / "df40-test" / "manifest.jsonl",
    "wilddeepfake": REPO / "data" / "wilddeepfake-test" / "manifest.jsonl",
    "ffpp-cropped": REPO / "data" / "ffpp-face-cropped" / "manifest.jsonl",
    "ffhq-facefusion": REPO / "data" / "ffhq-facefusion" / "manifest.jsonl",
}


def load_manifest(path: Path) -> list[dict]:
    rows = []
    seen = set()
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["truth"] not in ("authentic", "generated"):
            raise SystemExit("manifest truth must be authentic or generated: " + str(r["truth"]))
        if r["image"] in seen:
            continue
        seen.add(r["image"])
        rows.append({"image": r["image"], "truth": r["truth"],
                     "baseline_pred": None, "baseline_p_generated": None})
    return rows


def load_benchmark() -> list[dict]:
    rows = []
    seen = set()
    for line in BASELINE.read_text().splitlines():
        r = json.loads(line)
        if r["image"] in seen:
            continue
        seen.add(r["image"])
        rows.append({"image": r["image"], "truth": r["truth"],
                     "baseline_pred": r.get("predicted"),
                     "baseline_p_generated": (r.get("probabilities") or {}).get("generated")})
    return rows


def pilot_subset(rows: list[dict], n: int, seed: int) -> list[dict]:
    """Balanced, deterministic subset: n/2 per class, drawn from path-sorted lists."""
    rng = random.Random(seed)
    pos = sorted([r for r in rows if r["truth"] == "generated"], key=lambda r: r["image"])
    neg = sorted([r for r in rows if r["truth"] == "authentic"], key=lambda r: r["image"])
    rng.shuffle(pos)
    rng.shuffle(neg)
    k = n // 2
    out = pos[:k] + neg[:k]
    rng.shuffle(out)
    return out

# --------------------------------------------------------------------------- providers

def provider_for(model: str) -> str:
    return "openai" if model == "gpt-6-luna" or model.startswith("openai/") else "openrouter"


def build_request(model: str, prompt: dict, views: list[tuple[str, str]]) -> tuple[str, dict, str]:
    provider = provider_for(model)
    if provider == "openai":
        content = [{"type": "input_text", "text": prompt["caption"]}]
        for mime, b64 in views:
            content.append({"type": "input_image", "image_url": "data:" + mime + ";base64," + b64})
        body = {
            "model": model.removeprefix("openai/"),
            "input": [{"role": "user", "content": content}],
            "questions": [{
                "type": "choice",
                "name": "verdict",
                "instructions": prompt["instructions"],
                "choices": [{"value": k, "description": v} for k, v in prompt["states"].items()],
            }],
        }
        return OPENAI_URL, body, os.environ.get("OPENAI_API_KEY", "")
    state = [prompt["caption"]] + [{"type": "image_url", "image_url": {"url": "data:" + mime + ";base64," + b64}}
                                   for mime, b64 in views]
    body = {
        "model": model,
        "state": state,
        "questions": {"verdict": {"type": "choice", "instructions": prompt["instructions"],
                                  "criteria": dict(prompt["states"])}},
    }
    return OPENROUTER_URL, body, os.environ.get("OPENROUTER_API_KEY", "")


def openai_cost(usage: dict) -> float | None:
    if not usage or usage.get("input_tokens") is None:
        return None
    d = usage.get("input_tokens_details") or {}
    cached = d.get("cached_tokens") or 0
    writes = d.get("cache_write_tokens") or 0
    ttl = d.get("cache_write_tokens_details") or {}
    w30 = ttl.get("ttl_30m_tokens", writes) or 0
    w12 = ttl.get("ttl_12h_tokens", 0) or 0
    plain = max(0, usage["input_tokens"] - cached - w30 - w12)
    usd = plain * 0.10 + cached * 0.01 + w30 * 0.125 + w12 * 0.25
    if usage["input_tokens"] > 272_000:
        usd *= 2
    return usd / 1_000_000


def parse_answer(raw: dict) -> tuple[str | None, dict, str | None]:
    answers = raw.get("answers")
    a = None
    if isinstance(answers, list) and answers:
        a = answers[0]
    elif isinstance(answers, dict):
        a = answers.get("verdict") or next(iter(answers.values()), None)
    if not isinstance(a, dict):
        return None, {}, "no answer"
    choice = a.get("choice")
    probs: dict[str, float] = {}
    p = a.get("probabilities")
    if isinstance(p, list):
        for item in p:
            if isinstance(item, dict) and "value" in item:
                probs[str(item["value"])] = float(item.get("probability", 0.0))
    elif isinstance(p, dict):
        probs = {str(k): float(v) for k, v in p.items()}
    return (str(choice) if choice is not None else None), probs, None


def call(model: str, prompt: dict, views: list[tuple[str, str]], timeout: float = 120) -> dict:
    # Providers such as Cloudflare Clef reject PNGs over ~4 MB (matching src/image_prep.rs).
    if "clef" in model and any(m == "image/png" and len(b) * 3 // 4 > 3_500_000 for m, b in views):
        views = _views_as_jpeg(views)
    url, body, key = build_request(model, prompt, views)
    provider = provider_for(model)
    if not key:
        return {"error": "missing API key"}
    data = json.dumps(body).encode()
    retried_jpeg = False
    last = "unknown"
    for attempt in range(4):
        t0 = time.time()
        req = urllib.request.Request(url, data=data, method="POST", headers={
            "Authorization": "Bearer " + key, "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = json.loads(resp.read().decode())
            latency = int((time.time() - t0) * 1000)
            choice, probs, err = parse_answer(raw)
            usage = raw.get("usage") or {}
            cost = openai_cost(usage) if provider == "openai" else usage.get("cost")
            out = {"choice": choice, "probabilities": probs, "latency_ms": latency,
                   "usage": usage, "cost": cost, "served_model": raw.get("model")}
            if err or choice is None:
                out["error"] = err or "no choice"
            return out
        except urllib.error.HTTPError as e:
            text = e.read().decode(errors="replace")[:300].replace(key, "<redacted>")
            last = "HTTP " + str(e.code) + ": " + text
            if e.code in (400, 413, 422) and not retried_jpeg and any(m == "image/png" for m, _ in views):
                retried_jpeg = True
                views = _views_as_jpeg(views)
                _, body, _ = build_request(model, prompt, views)
                data = json.dumps(body).encode()
                continue
            if e.code in (408, 429, 500, 502, 503, 504):
                time.sleep(1.5 * (attempt + 1))
                continue
            return {"error": last}
        except Exception as e:  # network errors
            last = (type(e).__name__ + ": " + str(e)[:200]).replace(key, "<redacted>")
            time.sleep(1.5 * (attempt + 1))
    return {"error": last}


# --------------------------------------------------------------------------- ledger

_ledger_lock = threading.Lock()


def ledger_total() -> float:
    if not LEDGER.exists():
        return 0.0
    total = 0.0
    for line in LEDGER.read_text().splitlines():
        if line.strip():
            total += float(json.loads(line).get("cost") or 0.0)
    return total


def ledger_add(entry: dict) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with _ledger_lock:
        with LEDGER.open("a") as f:
            f.write(json.dumps(entry) + "\n")

# --------------------------------------------------------------------------- metrics

def prf(tp: int, fp: int, fn: int, tn: int) -> dict:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    n = tp + fp + fn + tn
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
            "accuracy": round((tp + tn) / n, 4) if n else 0.0,
            "fpr": round(fp / (fp + tn), 4) if fp + tn else 0.0,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": n}


def confusion(rows: list[dict], pred_key: str = "predicted") -> dict:
    tp = sum(1 for r in rows if r["truth"] == "generated" and r[pred_key] == "generated")
    fp = sum(1 for r in rows if r["truth"] == "authentic" and r[pred_key] == "generated")
    fn = sum(1 for r in rows if r["truth"] == "generated" and r[pred_key] == "authentic")
    tn = sum(1 for r in rows if r["truth"] == "authentic" and r[pred_key] == "authentic")
    return prf(tp, fp, fn, tn)


def auroc(scores: list[float], labels: list[int]) -> float | None:
    pos = sum(labels)
    neg = len(labels) - pos
    if not pos or not neg:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    rp = sum(rk for rk, y in zip(ranks, labels) if y == 1)
    return (rp - pos * (pos + 1) / 2) / (pos * neg)


def threshold_sweep_at(scores: list[float], labels: list[int], t: float) -> dict:
    tp = sum(1 for s, y in zip(scores, labels) if y == 1 and s >= t)
    fp = sum(1 for s, y in zip(scores, labels) if y == 0 and s >= t)
    fn = sum(labels) - tp
    tn = len(labels) - sum(labels) - fp
    m = prf(tp, fp, fn, tn)
    m["threshold"] = t
    return m


def threshold_sweep(scores: list[float], labels: list[int]) -> dict:
    """Positive when score >= t. Best-F1 threshold, and best F1 among thresholds with FPR <= 0.10."""
    best = None
    best_lowfpr = None
    for t in sorted(set(scores)):
        m = threshold_sweep_at(scores, labels, t)
        if best is None or m["f1"] > best["f1"]:
            best = m
        if m["fpr"] <= 0.10 and (best_lowfpr is None or m["f1"] > best_lowfpr["f1"]):
            best_lowfpr = m
    return {"best_f1": best, "best_f1_fpr_le_0_10": best_lowfpr}


def score_of(probs: dict, prompt: dict, uncertain_weight: float = 0.5) -> float | None:
    if not probs:
        return None
    s = sum(probs.get(k, 0.0) for k in prompt["positive"])
    if "uncertain" in prompt["states"]:
        s += uncertain_weight * probs.get("uncertain", 0.0)
    return s


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if not r.get("error") and r.get("predicted")]
    out: dict = {"n": len(rows), "errors": len(rows) - len(ok)}
    out["argmax"] = confusion(ok)
    scored = [r for r in ok if r.get("score") is not None]
    if scored:
        labels = [1 if r["truth"] == "generated" else 0 for r in scored]
        scores = [r["score"] for r in scored]
        a = auroc(scores, labels)
        out["auroc"] = round(a, 4) if a is not None else None
        out["at_0_5"] = threshold_sweep_at(scores, labels, 0.5)
        sw = threshold_sweep(scores, labels)
        out["best_f1"] = sw["best_f1"]
        out["best_f1_fpr_le_0_10"] = sw["best_f1_fpr_le_0_10"]
        counts: dict = {}
        for r in ok:
            counts[str(r.get("choice"))] = counts.get(str(r.get("choice")), 0) + 1
        out["choice_counts"] = counts
    lat = sorted(r["latency_ms"] for r in ok if r.get("latency_ms") is not None)
    if lat:
        out["latency_ms_median"] = lat[len(lat) // 2]
    out["cost_usd"] = round(sum(float(r.get("cost") or 0.0) for r in rows), 6)
    toks = [(r.get("usage") or {}).get("input_tokens") for r in ok]
    toks = [t for t in toks if t is not None]
    if toks:
        out["input_tokens_mean"] = round(sum(toks) / len(toks), 1)
    return out

# --------------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="gpt-6-luna")
    ap.add_argument("--method", default="forensic", choices=METHODS,
                    help="baseline = the published Mode 1 prompt; forensic = face-modification prompt on the "
                         "image as sent by the baseline; upscale = enlarged image; two_view = full image plus "
                         "enlarged centre crop; residual = image plus amplified fine-detail view")
    ap.add_argument("--states", default="binary", choices=sorted(STATE_SETS),
                    help="decision states for the face-modification question")
    ap.add_argument("--prompt", default="forensic", choices=PROMPT_SETS,
                    help="face-modification prompt: forensic checklist, or short direct deepfake question")
    ap.add_argument("--scale", type=int, default=3, help="enlargement factor for upscale/two_view/residual")
    ap.add_argument("--pilot", type=int, default=0, help="score a balanced pilot of N images instead of all 1,000")
    ap.add_argument("--limit", type=int, help="score only the first N selected images (smoke test)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--threshold", type=float, default=0.5,
                    help="also report metrics when the manipulation score is >= this value")
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--output", type=Path, help="output directory (default face-mod/results/<run name>)")
    ap.add_argument("--budget", type=float, default=1.40, help="USD cap across all runs in the ledger")
    ap.add_argument("--dry-run", action="store_true", help="build inputs and print the plan, no API calls")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dataset", default="hemg", choices=sorted(DATASETS),
                    help="evaluation set: hemg (default, the published Face-swap deepfakes benchmark) or a "
                         "prepared manifest under data/")
    ap.add_argument("--manifest", type=Path, help="custom manifest.jsonl (overrides --dataset)")
    ap.add_argument("--dataset-name", help="name used in the output directory for --manifest runs")
    args = ap.parse_args()

    if args.manifest:
        dataset = args.dataset_name or args.manifest.resolve().parent.name
        rows = load_manifest(args.manifest)
    elif args.dataset != "hemg":
        dataset = args.dataset
        rows = load_manifest(DATASETS[dataset])
    else:
        dataset = "hemg"
        rows = load_benchmark()
    if args.pilot:
        rows = pilot_subset(rows, args.pilot, args.seed)
    if args.limit is not None:
        rows = rows[: args.limit]
    prompt = prompt_for(args.method, args.states, args.prompt)
    tag = args.model.replace("/", "_").replace("~", "") + "-" + args.method
    if args.method != "baseline":
        tag += "-" + args.states
        if args.prompt != "forensic":
            tag += "-" + args.prompt
    if args.method in ("upscale", "two_view", "residual"):
        tag += "-x" + str(args.scale)
    tag += "-pilot" + str(args.pilot) if args.pilot else "-full"
    if dataset != "hemg":
        tag = dataset + "-" + tag
    out_dir = args.output or (HERE / "results" / tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "results.jsonl"

    done: set[str] = set()
    if path.exists() and not args.overwrite:
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if not r.get("error"):
                done.add(r["image"])
    todo = [r for r in rows if r["image"] not in done]

    views_mult = 2 if args.method in ("two_view", "residual") else 1
    worst = WORST_CASE_PER_CALL.get(args.model, 0.002) * len(todo) * views_mult
    spent = ledger_total()
    n_fake = sum(r["truth"] == "generated" for r in rows)
    print("dataset " + dataset)
    print("run " + tag + ": " + str(len(rows)) + " images (" + str(n_fake) + " fake), " + str(len(todo))
          + " to score, model " + args.model + " via " + provider_for(args.model), flush=True)
    print("ledger spent " + format(spent, ".4f") + " USD; worst-case this run " + format(worst, ".4f")
          + " USD; budget " + format(args.budget, ".2f") + " USD", flush=True)
    if args.dry_run:
        v = views_for(rows[0]["image"], args.method, args.scale)
        print("prompt:", json.dumps({k: prompt[k] for k in ("caption", "instructions", "states")}, indent=1))
        print("views:", [(m, len(b) * 3 // 4, Image.open(io.BytesIO(base64.b64decode(b))).size) for m, b in v])
        return
    if spent + worst > args.budget:
        sys.exit("budget check failed: lower --limit/--pilot or raise --budget deliberately")

    lock = threading.Lock()
    counter = {"n": 0, "err": 0}
    mode = "w" if args.overwrite else "a"
    with path.open(mode) as f:
        def work(rec: dict) -> None:
            views = views_for(rec["image"], args.method, args.scale)
            res = call(args.model, prompt, views)
            row = {"image": rec["image"], "truth": rec["truth"], "model": args.model,
                   "method": args.method, "states": args.states, **res}
            if not res.get("error"):
                probs = res.get("probabilities") or {}
                s = score_of(probs, prompt)
                row["score"] = s
                choice = res.get("choice")
                if choice in prompt["positive"]:
                    row["predicted"] = "generated"
                elif choice in prompt["negative"]:
                    row["predicted"] = "authentic"
                elif s is not None:
                    row["predicted"] = "generated" if s >= 0.5 else "authentic"
                row["baseline_pred"] = rec["baseline_pred"]
                row["baseline_p_generated"] = rec["baseline_p_generated"]
            if res.get("cost") is not None:
                ledger_add({"run": tag, "image": Path(rec["image"]).name, "model": args.model,
                            "cost": res["cost"], "t": round(time.time())})
            with lock:
                f.write(json.dumps(row) + "\n")
                f.flush()
                counter["n"] += 1
                counter["err"] += bool(res.get("error"))
                if counter["n"] % 50 == 0 or counter["n"] == len(todo):
                    print("  [" + str(counter["n"]) + "/" + str(len(todo)) + "] " + str(counter["err"]) + " err",
                          flush=True)
        with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
            list(pool.map(work, todo))

    by_image: dict[str, dict] = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r["image"] not in by_image or not r.get("error"):
            by_image[r["image"]] = r
    wanted = {r["image"] for r in rows}
    final = [r for img, r in by_image.items() if img in wanted]
    summary = {"run": tag, "dataset": dataset, "model": args.model, "method": args.method,
               "states": None if args.method == "baseline" else args.states,
               "prompt_set": None if args.method == "baseline" else args.prompt,
               "scale": args.scale if args.method in ("upscale", "two_view", "residual") else None,
               "pilot": args.pilot or None, "seed": args.seed,
               "prompt": {k: prompt[k] for k in ("caption", "instructions", "states")}}
    summary.update(summarize(final))
    ok = [r for r in final if not r.get("error") and r.get("score") is not None]
    if ok and args.threshold != 0.5:
        labels = [1 if r["truth"] == "generated" else 0 for r in ok]
        summary["at_" + str(args.threshold)] = threshold_sweep_at([r["score"] for r in ok], labels, args.threshold)
    # GPT-6 Luna baseline (published Mode 1) on exactly the same images (Hemg only; other sets
    # have no published baseline and are compared with their own baseline runs instead).
    if dataset == "hemg":
        ids = {x["image"] for x in final}
        base = [r for r in rows if r["image"] in ids]
        bl = [{"truth": r["truth"], "predicted": r["baseline_pred"]} for r in base if r["baseline_pred"]]
        summary["luna_baseline_same_images"] = confusion(bl)
        blp = [r for r in base if r["baseline_p_generated"] is not None]
        if blp:
            a = auroc([r["baseline_p_generated"] for r in blp], [1 if r["truth"] == "generated" else 0 for r in blp])
            summary["luna_baseline_same_images"]["auroc"] = round(a, 4) if a is not None else None
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "prompt"}, indent=1))
    print("ledger total now " + format(ledger_total(), ".4f") + " USD")


if __name__ == "__main__":
    main()
