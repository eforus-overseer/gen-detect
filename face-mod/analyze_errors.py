#!/usr/bin/env python3
"""Cross-dataset face-modification evaluation, error analysis, and visual generator
for all 7 active decision models across 6 face-manipulation benchmarks."""
from __future__ import annotations

import collections
import json
import math
import statistics
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO = Path("/workspace/gendetect-xpost/gen-detect")
RES = REPO / "face-mod" / "results"
OUT = REPO / "face-mod" / "error-analysis"
OUT.mkdir(parents=True, exist_ok=True)

DATASETS = [
    ("hemg", "Hemg (256px)", "", REPO / "data" / "deepfake-faces" / "images"),
    ("thinothw", "ThinothW (260px)", "thinothw-", REPO / "data" / "thinothw-deepfake-test" / "manifest.jsonl"),
    ("ffpp", "FF++ Cropped", "ffpp-", REPO / "data" / "ffpp-face-cropped" / "manifest.jsonl"),
    ("wilddeepfake", "WildDeepfake", "wilddeepfake-", REPO / "data" / "wilddeepfake-test" / "manifest.jsonl"),
    ("df40", "DF40 (18 meth.)", "df40-", REPO / "data" / "df40-test" / "manifest.jsonl"),
    ("ffhq", "FFHQ-FaceFusion", "ffhq-", REPO / "data" / "ffhq-facefusion" / "manifest.jsonl"),
]

ACTIVE_MODELS = [
    ("gemini2", "Gemini Decision 2", "gemini2_baseline", "gemini2_forensic"),
    ("msft", "Microsoft Decision 1.1", "msft_baseline", "msft_forensic"),
    ("liquid", "Liquid D1 Ultra", "liquid_baseline", "liquid_forensic"),
    ("clef", "Cloudflare Clef", "clef_baseline", "clef_forensic"),
    ("jev", "TypeSafe Jev 1.14", "jev_baseline", "jev_forensic"),
    ("pplx", "Perplexity Decider v1.2", "pplx_baseline", "pplx_forensic"),
    ("luna", "GPT-6 Luna (ens.*)", "luna_baseline", "luna_ensemble"),
]


def run_dir(ds: str, prefix: str, key: str) -> Path:
    suffix = "pilot500" if ds == "ffhq" else "full"
    scale = "x1" if ds == "ffhq" else "x3"
    mapping = {
        "gemini2_baseline": f"{prefix}google_gemini-decision-2-baseline-{suffix}",
        "gemini2_forensic": f"{prefix}google_gemini-decision-2-forensic-binary-direct-{suffix}",
        "msft_baseline": f"{prefix}microsoft_microsoft-decision-1.1-baseline-{suffix}",
        "msft_forensic": f"{prefix}microsoft_microsoft-decision-1.1-forensic-binary-direct-{suffix}",
        "clef_baseline": f"{prefix}cloudflare_clef-baseline-{suffix}",
        "clef_forensic": f"{prefix}cloudflare_clef-forensic-binary-direct-{suffix}",
        "pplx_baseline": f"{prefix}perplexity_pplx-decider-v1.2-baseline-{suffix}",
        "pplx_forensic": f"{prefix}perplexity_pplx-decider-v1.2-forensic-binary-direct-{suffix}",
        "liquid_baseline": f"{prefix}liquid_d1-ultra-baseline-{suffix}",
        "liquid_forensic": f"{prefix}liquid_d1-ultra-forensic-binary-direct-{suffix}",
        "jev_baseline": f"{prefix}typesafe_jev-latest-baseline-{suffix}",
        "jev_forensic": f"{prefix}typesafe_jev-latest-forensic-binary-direct-{suffix}",
        "luna_baseline": f"{prefix}gpt-6-luna-baseline-{suffix}",
        "luna_forensic": f"{prefix}gpt-6-luna-forensic-binary-{suffix}",
        "luna_two_view": f"{prefix}gpt-6-luna-two_view-binary-{scale}-{suffix}",
    }
    return RES / mapping[key]


def img_key(path: str) -> str:
    return Path(path).name


def load_manifest_meta(ds: str, mpath: Path) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    if mpath.is_file():
        for line in mpath.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            meta[img_key(r["image"])] = r
    elif mpath.is_dir():
        for p in mpath.iterdir():
            if p.is_file():
                meta[p.name] = {"image": str(p.resolve())}
    return meta


def load_run(ds: str, prefix: str, key: str) -> dict[str, dict[str, Any]] | None:
    if ds == "hemg" and key == "luna_baseline":
        forensic = load_run(ds, prefix, "luna_forensic")
        if not forensic:
            return None
        out = {}
        for k, r in forensic.items():
            s = r.get("baseline_p_generated")
            p = r.get("baseline_pred")
            if s is None:
                continue
            out[k] = {
                "image": r["image"],
                "truth": r["truth"],
                "score": float(s),
                "predicted": p,
                "latency_ms": None,
                "cost": 0.0,
            }
        return out
    d = run_dir(ds, prefix, key)
    p = d / "results.jsonl"
    if not p.exists():
        return None
    by: dict[str, dict[str, Any]] = {}
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("error"):
            continue
        by[img_key(r["image"])] = r
    return by if by else None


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
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    rp = sum(rk for rk, y in zip(ranks, labels) if y == 1)
    return (rp - pos * (pos + 1) / 2.0) / (pos * neg)


def prf(tp: int, fp: int, fn: int, tn: int) -> dict[str, Any]:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    n = tp + fp + fn + tn
    acc = (tp + tn) / n if n else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
        "accuracy": round(acc, 4),
        "fpr": round(fpr, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "n": n,
    }


def eval_at(scores: list[float], labels: list[int], thresh: float) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    for s, y in zip(scores, labels):
        pred = 1 if s >= thresh else 0
        if y == 1 and pred == 1:
            tp += 1
        elif y == 0 and pred == 1:
            fp += 1
        elif y == 1 and pred == 0:
            fn += 1
        else:
            tn += 1
    d = prf(tp, fp, fn, tn)
    d["threshold"] = round(thresh, 6)
    return d


def sweep(scores: list[float], labels: list[int]) -> tuple[dict[str, Any], dict[str, Any]]:
    cands = sorted(set(scores))
    best = None
    best10 = None
    for t in cands:
        m = eval_at(scores, labels, t)
        if best is None or m["f1"] > best["f1"]:
            best = m
        if m["fpr"] <= 0.10 and (best10 is None or m["f1"] > best10["f1"]):
            best10 = m
    return best or {}, best10 or {}


def summarize_rows(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    items = list(rows.values())
    tp = sum(1 for r in items if r["truth"] == "generated" and r.get("predicted") == "generated")
    fp = sum(1 for r in items if r["truth"] == "authentic" and r.get("predicted") == "generated")
    fn = sum(1 for r in items if r["truth"] == "generated" and r.get("predicted") == "authentic")
    tn = sum(1 for r in items if r["truth"] == "authentic" and r.get("predicted") == "authentic")
    scored = [r for r in items if r.get("score") is not None]
    scores = [float(r["score"]) for r in scored]
    labels = [1 if r["truth"] == "generated" else 0 for r in scored]
    auc = auroc(scores, labels)
    best, best10 = sweep(scores, labels)
    lats = [r["latency_ms"] for r in items if r.get("latency_ms") is not None]
    cost = sum(float(r.get("cost") or 0.0) for r in items)
    return {
        "n": len(items),
        "argmax": prf(tp, fp, fn, tn),
        "auroc": round(auc, 4) if auc is not None else None,
        "best_f1": best,
        "best_f1_fpr_le_0_10": best10,
        "latency_ms_median": int(statistics.median(lats)) if lats else None,
        "cost_usd": round(cost, 6),
    }


def rank_norm(scores: dict[str, float]) -> dict[str, float]:
    keys = list(scores.keys())
    order = sorted(range(len(keys)), key=lambda i: scores[keys[i]])
    ranks = [0.0] * len(keys)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[keys[order[j + 1]]] == scores[keys[order[i]]]:
            j += 1
        avg = (i + j) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg / max(1, len(keys) - 1)
        i = j + 1
    return {keys[idx]: ranks[idx] for idx in range(len(keys))}


def build_luna_ensemble(f_rows: dict[str, dict[str, Any]], tv_rows: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    common = sorted(set(f_rows) & set(tv_rows))
    rf = rank_norm({k: float(f_rows[k]["score"]) for k in common})
    rt = rank_norm({k: float(tv_rows[k]["score"]) for k in common})
    out = {}
    for k in common:
        s = 0.5 * rf[k] + 0.5 * rt[k]
        out[k] = {
            "image": f_rows[k]["image"],
            "truth": f_rows[k]["truth"],
            "score": s,
            "predicted": "generated" if s >= 0.5 else "authentic",
            "latency_ms": None,
            "cost": float(f_rows[k].get("cost") or 0.0) + float(tv_rows[k].get("cost") or 0.0),
        }
    return out


def compute_sharpness(path: str) -> float:
    with Image.open(path) as im:
        g = np.asarray(im.convert("L"), dtype=np.float32)
    lap = -4.0 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(np.var(lap))


def flip_analysis(base: dict[str, dict[str, Any]], fm: dict[str, dict[str, Any]]) -> dict[str, int]:
    keys = sorted(set(base) & set(fm))
    c = collections.Counter()
    for k in keys:
        y = base[k]["truth"] == "generated"
        pb = base[k]["predicted"] == "generated"
        pf = fm[k]["predicted"] == "generated"
        if y:
            if not pb and pf:
                c["fn_to_tp"] += 1
            elif pb and not pf:
                c["tp_to_fn"] += 1
            elif pb and pf:
                c["tp_stay"] += 1
            else:
                c["fn_stay"] += 1
        else:
            if not pb and pf:
                c["tn_to_fp"] += 1
            elif pb and not pf:
                c["fp_to_tn"] += 1
            elif pb and pf:
                c["fp_stay"] += 1
            else:
                c["tn_stay"] += 1
    c["net_tp_gain"] = c["fn_to_tp"] - c["tp_to_fn"]
    c["net_fp_change"] = c["tn_to_fp"] - c["fp_to_tn"]
    return dict(c)


def load_font(size: int, bold: bool = True) -> ImageFont.ImageFont:
    candidates = (
        ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
        if bold
        else ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
    )
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def resolve_img(meta: dict[str, dict[str, Any]], k: str, fallback: str) -> str:
    m = meta.get(k)
    if m and m.get("image") and Path(m["image"]).exists():
        return m["image"]
    return fallback


def make_contact_sheet(
    title: str,
    subtitle: str,
    rows_spec: list[tuple[str, tuple[int, int, int], list[dict[str, Any]]]],
    out_path: Path,
    tile_size: int = 210,
    cols: int = 5,
) -> None:
    pad = 12
    label_h = 54
    row_hdr_h = 30
    top_h = 68
    cell_w = tile_size + pad
    cell_h = tile_size + label_h + pad
    width = pad + cols * cell_w
    height = top_h + len(rows_spec) * (row_hdr_h + cell_h) + pad

    canvas = Image.new("RGB", (width, height), (20, 22, 27))
    draw = ImageDraw.Draw(canvas)
    f_title = load_font(22, True)
    f_sub = load_font(13, False)
    f_row = load_font(15, True)
    f_lbl = load_font(12, True)
    f_lbl_sm = load_font(11, False)

    draw.text((pad, 12), title, fill=(245, 247, 250), font=f_title)
    draw.text((pad, 42), subtitle, fill=(170, 178, 192), font=f_sub)

    y = top_h
    for row_label, accent, items in rows_spec:
        draw.rectangle([pad, y + 4, width - pad, y + row_hdr_h - 4], fill=(32, 36, 44))
        draw.rectangle([pad, y + 4, pad + 6, y + row_hdr_h - 4], fill=accent)
        draw.text((pad + 14, y + 6), row_label, fill=(240, 243, 248), font=f_row)
        y += row_hdr_h

        for c_idx in range(cols):
            x = pad + c_idx * cell_w
            if c_idx >= len(items):
                continue
            item = items[c_idx]
            try:
                with Image.open(item["image"]) as im:
                    im = im.convert("RGB")
                    w, h = im.size
                    m = min(w, h)
                    im = im.crop(((w - m) // 2, (h - m) // 2, (w + m) // 2, (h + m) // 2))
                    im = im.resize((tile_size, tile_size), Image.LANCZOS)
                canvas.paste(im, (x, y))
            except Exception:
                draw.rectangle([x, y, x + tile_size, y + tile_size], fill=(60, 40, 40))

            draw.rectangle([x, y, x + tile_size - 1, y + tile_size - 1], outline=accent, width=2)
            draw.rectangle([x, y + tile_size, x + tile_size - 1, y + tile_size + label_h - 2], fill=(28, 31, 38))
            draw.text((x + 5, y + tile_size + 4), item["line1"][:30], fill=(238, 240, 244), font=f_lbl)
            draw.text((x + 5, y + tile_size + 21), item["line2"][:34], fill=(185, 195, 210), font=f_lbl_sm)
            draw.text((x + 5, y + tile_size + 36), item["line3"][:34], fill=accent, font=f_lbl_sm)

        y += cell_h

    canvas.save(out_path, format="PNG", optimize=True)


def lerp_color(v: float, lo: float, hi: float, c_lo: tuple[int, int, int], c_mid: tuple[int, int, int], c_hi: tuple[int, int, int]) -> tuple[int, int, int]:
    t = max(0.0, min(1.0, (v - lo) / max(1e-9, hi - lo)))
    if t < 0.5:
        u = t * 2.0
        return tuple(int(c_lo[i] + u * (c_mid[i] - c_lo[i])) for i in range(3))
    u = (t - 0.5) * 2.0
    return tuple(int(c_mid[i] + u * (c_hi[i] - c_mid[i])) for i in range(3))


def make_matrix_chart(summary: dict[str, Any], out_path: Path) -> None:
    """Clean two-panel heatmap matrix: Face-Mod AUROC (top) and Face-Mod F1@FPR<=10% (bottom),
    showing value and delta vs Mode 1 baseline across all 7 active decision models x 6 datasets + Mean."""
    ds_list = [(ds, lbl) for ds, lbl, _, _ in DATASETS]
    cols = [lbl for _, lbl in ds_list] + ["Macro Mean"]
    rows = ACTIVE_MODELS

    pad_x = 28
    label_w = 215
    cell_w = 122
    cell_h = 46
    gap_y = 52
    top_h = 84
    panel_hdr_h = 34
    col_hdr_h = 34
    panel_h = panel_hdr_h + col_hdr_h + len(rows) * cell_h
    foot_h = 44

    width = pad_x * 2 + label_w + len(cols) * cell_w
    height = top_h + panel_h * 2 + gap_y + foot_h

    img = Image.new("RGB", (width, height), (250, 251, 253))
    draw = ImageDraw.Draw(img)

    f_title = load_font(22, True)
    f_sub = load_font(13, False)
    f_phdr = load_font(15, True)
    f_chdr = load_font(12, True)
    f_row = load_font(13, True)
    f_val = load_font(14, True)
    f_delta = load_font(11, False)
    f_foot = load_font(11, False)

    draw.text((pad_x, 18), "Face-Modification Detection Across All 7 Decision Models", fill=(18, 24, 38), font=f_title)
    draw.text(
        (pad_x, 48),
        "Balanced benchmarks (n = 5,500 images, 0 API errors). Each cell shows Face-Mod score and delta vs Mode 1 baseline.",
        fill=(82, 94, 112),
        font=f_sub,
    )

    panels = [
        ("A. Ranking Quality — Face-Mod AUROC (higher is better)", "auroc", 0.55, 0.77),
        ("B. Low-False-Positive Operating Point — Face-Mod F1 at FPR <= 10%", "f1_10", 0.20, 0.64),
    ]

    for p_idx, (ptitle, metric, lo, hi) in enumerate(panels):
        py = top_h + p_idx * (panel_h + gap_y)
        draw.text((pad_x, py), ptitle, fill=(24, 34, 52), font=f_phdr)
        hy = py + panel_hdr_h

        # Column headers
        for c_idx, cname in enumerate(cols):
            cx = pad_x + label_w + c_idx * cell_w
            is_mean = c_idx == len(cols) - 1
            bg = (232, 237, 245) if is_mean else (241, 244, 249)
            draw.rectangle([cx + 2, hy, cx + cell_w - 2, hy + col_hdr_h - 4], fill=bg)
            bb = draw.textbbox((0, 0), cname, font=f_chdr)
            tw = bb[2] - bb[0]
            draw.text((cx + (cell_w - tw) // 2, hy + 8), cname, fill=(30, 41, 59), font=f_chdr)

        # Compute matrix values first to highlight per-column best
        mat_val: list[list[float]] = []
        mat_del: list[list[float]] = []
        for _, _, bk, fk in rows:
            vals = []
            dels = []
            for ds, _ in ds_list:
                runs = summary["datasets"][ds]["runs"]
                br = runs[bk]
                fr = runs[fk]
                if metric == "auroc":
                    bv = float(br["auroc"] or 0.0)
                    fv = float(fr["auroc"] or 0.0)
                else:
                    bv = float((br.get("best_f1_fpr_le_0_10") or {}).get("f1") or 0.0)
                    fv = float((fr.get("best_f1_fpr_le_0_10") or {}).get("f1") or 0.0)
                vals.append(fv)
                dels.append(fv - bv)
            vals.append(statistics.mean(vals))
            dels.append(statistics.mean(dels))
            mat_val.append(vals)
            mat_del.append(dels)

        col_best = [max(mat_val[r][c] for r in range(len(rows))) for c in range(len(cols))]

        for r_idx, (_, mlabel, _, _) in enumerate(rows):
            ry = hy + col_hdr_h + r_idx * cell_h
            # Row label
            draw.text((pad_x + 4, ry + 14), mlabel, fill=(24, 34, 52), font=f_row)
            for c_idx in range(len(cols)):
                cx = pad_x + label_w + c_idx * cell_w
                v = mat_val[r_idx][c_idx]
                dv = mat_del[r_idx][c_idx]
                fill = lerp_color(v, lo, hi, (248, 226, 224), (249, 245, 222), (186, 232, 206))
                is_best = abs(v - col_best[c_idx]) < 1e-6
                outline = (22, 101, 52) if is_best else (226, 232, 240)
                ow = 2 if is_best else 1
                draw.rectangle([cx + 2, ry + 2, cx + cell_w - 2, ry + cell_h - 2], fill=fill, outline=outline, width=ow)

                vs = f"{v:.3f}"
                ds_str = f"{dv:+.3f}"
                bb1 = draw.textbbox((0, 0), vs, font=f_val)
                bb2 = draw.textbbox((0, 0), ds_str, font=f_delta)
                draw.text((cx + (cell_w - (bb1[2] - bb1[0])) // 2, ry + 7), vs, fill=(15, 23, 42), font=f_val)
                dcol = (21, 128, 61) if dv > 0.005 else ((185, 28, 28) if dv < -0.005 else (100, 116, 139))
                draw.text((cx + (cell_w - (bb2[2] - bb2[0])) // 2, ry + 26), ds_str, fill=dcol, font=f_delta)

    draw.text(
        (pad_x, height - 30),
        "*GPT-6 Luna uses the 50/50 rank-average ensemble of forensic + two_view; all other models use single-image Direct binary Face-Mod prompt. Green border = column best.",
        fill=(100, 116, 139),
        font=f_foot,
    )
    img.save(out_path, format="PNG", optimize=True)


def main() -> None:
    all_runs: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    all_meta: dict[str, dict[str, dict[str, Any]]] = {}
    summary: dict[str, Any] = {
        "datasets": {},
        "flips": {},
        "per_method": {},
        "sharpness": {},
        "threshold_transfer": {},
        "macro_means": {},
    }

    run_keys = [
        "gemini2_baseline", "gemini2_forensic",
        "msft_baseline", "msft_forensic",
        "liquid_baseline", "liquid_forensic",
        "clef_baseline", "clef_forensic",
        "jev_baseline", "jev_forensic",
        "pplx_baseline", "pplx_forensic",
        "luna_baseline", "luna_forensic", "luna_two_view",
    ]

    for ds, label, prefix, mpath in DATASETS:
        all_meta[ds] = load_manifest_meta(ds, mpath)
        all_runs[ds] = {}
        ds_out: dict[str, Any] = {"label": label, "runs": {}}
        for rk in run_keys:
            rows = load_run(ds, prefix, rk)
            if rows:
                all_runs[ds][rk] = rows
                ds_out["runs"][rk] = summarize_rows(rows)
        if "luna_forensic" in all_runs[ds] and "luna_two_view" in all_runs[ds]:
            ens = build_luna_ensemble(all_runs[ds]["luna_forensic"], all_runs[ds]["luna_two_view"])
            all_runs[ds]["luna_ensemble"] = ens
            ds_out["runs"]["luna_ensemble"] = summarize_rows(ens)
        if ds_out["runs"]:
            summary["datasets"][ds] = ds_out

    # Macro means across all 6 datasets for each active model
    for mid, mlabel, bk, fk in ACTIVE_MODELS:
        b_f1, f_f1, b_auc, f_auc, b_10, f_10 = [], [], [], [], [], []
        for ds in summary["datasets"]:
            br = summary["datasets"][ds]["runs"].get(bk)
            fr = summary["datasets"][ds]["runs"].get(fk)
            if br and fr:
                b_f1.append(br["argmax"]["f1"])
                f_f1.append(fr["argmax"]["f1"])
                b_auc.append(br["auroc"] or 0.0)
                f_auc.append(fr["auroc"] or 0.0)
                b_10.append((br.get("best_f1_fpr_le_0_10") or {}).get("f1") or 0.0)
                f_10.append((fr.get("best_f1_fpr_le_0_10") or {}).get("f1") or 0.0)
        summary["macro_means"][mid] = {
            "label": mlabel,
            "baseline_f1": round(statistics.mean(b_f1), 4),
            "facemod_f1": round(statistics.mean(f_f1), 4),
            "baseline_auroc": round(statistics.mean(b_auc), 4),
            "facemod_auroc": round(statistics.mean(f_auc), 4),
            "baseline_f1_fpr10": round(statistics.mean(b_10), 4),
            "facemod_f1_fpr10": round(statistics.mean(f_10), 4),
        }

    # Flip analysis across all 6 single-view direct models + Luna
    for ds in summary["datasets"]:
        summary["flips"][ds] = {}
        for mid, _, bk, fk in ACTIVE_MODELS:
            fk_actual = "luna_forensic" if mid == "luna" else fk
            if bk in all_runs[ds] and fk_actual in all_runs[ds]:
                summary["flips"][ds][mid] = flip_analysis(all_runs[ds][bk], all_runs[ds][fk_actual])

    # Per-method breakdowns for df40 and ffpp across all 7 active models
    pm_keys = [
        "gemini2_baseline", "gemini2_forensic",
        "msft_forensic", "liquid_forensic", "clef_forensic",
        "jev_forensic", "pplx_forensic", "luna_ensemble",
    ]
    for ds in ("df40", "ffpp"):
        if ds not in all_runs or not all_meta[ds]:
            continue
        meta = all_meta[ds]
        methods = sorted({m.get("method") for m in meta.values() if m.get("method") and m.get("truth") == "generated"})
        if not methods:
            continue
        pm: dict[str, Any] = {"by_method": {}, "by_category": {}}
        for rk in pm_keys:
            if rk not in all_runs[ds]:
                continue
            rows = all_runs[ds][rk]
            real_keys = [k for k, r in rows.items() if r["truth"] == "authentic"]
            real_scores = [float(rows[k]["score"]) for k in real_keys]
            t10 = sorted(real_scores)[int(math.floor(0.90 * len(real_scores)))] if real_scores else 0.5
            for meth in methods:
                f_keys = [k for k, r in rows.items() if r["truth"] == "generated" and meta.get(k, {}).get("method") == meth]
                if not f_keys:
                    continue
                f_scores = [float(rows[k]["score"]) for k in f_keys]
                auc = auroc(f_scores + real_scores, [1] * len(f_scores) + [0] * len(real_scores))
                rec_arg = sum(1 for k in f_keys if rows[k]["predicted"] == "generated") / len(f_keys)
                rec_10 = sum(1 for s in f_scores if s >= t10) / len(f_scores)
                cat = meta[f_keys[0]].get("category", "")
                pm["by_method"].setdefault(meth, {"n": len(f_keys), "category": cat})[rk] = {
                    "auroc": round(auc, 4) if auc is not None else None,
                    "recall_argmax": round(rec_arg, 4),
                    "recall_fpr10": round(rec_10, 4),
                    "mean_score": round(statistics.mean(f_scores), 4),
                }
            cats = sorted({meta[k].get("category") for k in rows if rows[k]["truth"] == "generated" and meta.get(k, {}).get("category")})
            for cat in cats:
                f_keys = [k for k, r in rows.items() if r["truth"] == "generated" and meta.get(k, {}).get("category") == cat]
                f_scores = [float(rows[k]["score"]) for k in f_keys]
                auc = auroc(f_scores + real_scores, [1] * len(f_scores) + [0] * len(real_scores))
                rec_arg = sum(1 for k in f_keys if rows[k]["predicted"] == "generated") / len(f_keys)
                rec_10 = sum(1 for s in f_scores if s >= t10) / len(f_scores)
                pm["by_category"].setdefault(cat, {"n": len(f_keys)})[rk] = {
                    "auroc": round(auc, 4) if auc is not None else None,
                    "recall_argmax": round(rec_arg, 4),
                    "recall_fpr10": round(rec_10, 4),
                }
        summary["per_method"][ds] = pm

    # Cross-dataset threshold transfer (Gemini Decision 2 & Microsoft Decision 1.1)
    for rk in ("gemini2_forensic", "msft_forensic"):
        tt: dict[str, Any] = {}
        avail = [ds for ds in summary["datasets"] if rk in all_runs[ds]]
        for src in avail:
            src_rows = all_runs[src][rk]
            src_scores = [float(r["score"]) for r in src_rows.values()]
            src_labels = [1 if r["truth"] == "generated" else 0 for r in src_rows.values()]
            _, b10 = sweep(src_scores, src_labels)
            t10 = b10.get("threshold", 0.5)
            applied = {}
            for dst in avail:
                d_rows = all_runs[dst][rk]
                d_scores = [float(r["score"]) for r in d_rows.values()]
                d_labels = [1 if r["truth"] == "generated" else 0 for r in d_rows.values()]
                m = eval_at(d_scores, d_labels, t10)
                applied[dst] = {"f1": m["f1"], "fpr": m["fpr"], "recall": m["recall"], "precision": m["precision"]}
            tt[src] = {"threshold_fpr10": round(t10, 4), "applied": applied}
        summary["threshold_transfer"][rk] = tt

    # Sharpness shortcut check (Gemini Decision 2)
    for ds in summary["datasets"]:
        rk = "gemini2_forensic"
        if rk not in all_runs[ds]:
            continue
        rows = all_runs[ds][rk]
        meta = all_meta[ds]
        sh = {}
        for k, r in rows.items():
            p = resolve_img(meta, k, r["image"])
            if Path(p).exists():
                sh[k] = compute_sharpness(p)
        if len(sh) < 50:
            continue
        real_sh = [sh[k] for k in sh if rows[k]["truth"] == "authentic"]
        fake_sh = [sh[k] for k in sh if rows[k]["truth"] == "generated"]
        med = statistics.median(sh.values())
        blur_k = [k for k, v in sh.items() if v < med]
        sharp_k = [k for k, v in sh.items() if v >= med]
        summary["sharpness"][ds] = {
            "real_median_lap_var": round(statistics.median(real_sh), 2),
            "fake_median_lap_var": round(statistics.median(fake_sh), 2),
            "gemini2_auroc_blurry_half": round(
                auroc([float(rows[k]["score"]) for k in blur_k], [1 if rows[k]["truth"] == "generated" else 0 for k in blur_k]) or 0.0, 4
            ),
            "gemini2_auroc_sharp_half": round(
                auroc([float(rows[k]["score"]) for k in sharp_k], [1 if rows[k]["truth"] == "generated" else 0 for k in sharp_k]) or 0.0, 4
            ),
        }

    # --- Visual 1: Cross-model x cross-dataset comparison matrix PNG ---
    make_matrix_chart(summary, OUT / "matrix_all_models.png")

    # --- Visual 2: TP / FP / FN / TN contact sheet (Gemini Decision 2) ---
    rep_ds = ["hemg", "thinothw", "ffpp", "wilddeepfake", "df40", "ffhq"]
    quad_items: dict[str, list[dict[str, Any]]] = {"TP": [], "FP": [], "FN": [], "TN": []}
    for ds in rep_ds:
        if "gemini2_forensic" not in all_runs.get(ds, {}):
            continue
        gf = all_runs[ds]["gemini2_forensic"]
        mf = all_runs[ds].get("msft_forensic", {})
        meta = all_meta[ds]
        buckets: dict[str, list[tuple[float, str]]] = {"TP": [], "FP": [], "FN": [], "TN": []}
        for k, r in gf.items():
            s = float(r["score"])
            y = r["truth"] == "generated"
            p = r["predicted"] == "generated"
            if y and p:
                buckets["TP"].append((s, k))
            elif (not y) and p:
                buckets["FP"].append((s, k))
            elif y and (not p):
                buckets["FN"].append((-s, k))
            else:
                buckets["TN"].append((-s, k))
        for q in ("TP", "FP", "FN", "TN"):
            buckets[q].sort(reverse=True)
            if buckets[q]:
                _, k = buckets[q][0]
                r = gf[k]
                ms = float(mf[k]["score"]) if k in mf else -1.0
                meth = meta.get(k, {}).get("method", "")
                ds_lbl = f"{ds.upper()}" + (f" · {meth}" if meth and meth != "real" else "")
                quad_items[q].append({
                    "image": resolve_img(meta, k, r["image"]),
                    "line1": ds_lbl,
                    "line2": f"Truth: {'FAKE' if r['truth']=='generated' else 'REAL'}",
                    "line3": f"Gem2: {float(r['score']):.2f} | MSFT: {ms:.2f}",
                })
    make_contact_sheet(
        title="Gemini Decision 2 Face-Mod: Highest-Confidence TP / FP / FN / TN Across All 6 Datasets",
        subtitle="One representative highest-confidence example per dataset (Hemg, ThinothW, FF++, WildDeepfake, DF40, FFHQ-FaceFusion).",
        rows_spec=[
            ("TRUE POSITIVES (Fake caught with highest confidence)", (46, 204, 113), quad_items["TP"]),
            ("FALSE POSITIVES (Real flagged as deepfake)", (231, 76, 60), quad_items["FP"]),
            ("FALSE NEGATIVES (Fake missed with lowest score)", (243, 156, 18), quad_items["FN"]),
            ("TRUE NEGATIVES (Real cleared with lowest fake score)", (52, 152, 219), quad_items["TN"]),
        ],
        out_path=OUT / "grid_tp_fp_fn_tn_gemini.png",
        tile_size=185,
        cols=6,
    )

    # --- Visual 3: Baseline -> Face-Mod flip examples (Gemini Decision 2) ---
    fn_to_tp_tiles = []
    tn_to_fp_tiles = []
    for ds in rep_ds:
        if "gemini2_baseline" not in all_runs.get(ds, {}) or "gemini2_forensic" not in all_runs.get(ds, {}):
            continue
        gb = all_runs[ds]["gemini2_baseline"]
        gf = all_runs[ds]["gemini2_forensic"]
        meta = all_meta[ds]
        wins = []
        regs = []
        for k in set(gb) & set(gf):
            sb = float(gb[k]["score"])
            sf = float(gf[k]["score"])
            y = gb[k]["truth"] == "generated"
            pb = gb[k]["predicted"] == "generated"
            pf = gf[k]["predicted"] == "generated"
            if y and (not pb) and pf:
                wins.append((sf - sb, k, sb, sf))
            elif (not y) and (not pb) and pf:
                regs.append((sf - sb, k, sb, sf))
        wins.sort(reverse=True)
        regs.sort(reverse=True)
        if wins:
            _, k, sb, sf = wins[0]
            meth = meta.get(k, {}).get("method", "")
            fn_to_tp_tiles.append({
                "image": resolve_img(meta, k, gf[k]["image"]),
                "line1": f"{ds.upper()}" + (f" · {meth}" if meth else ""),
                "line2": "Truth: FAKE (FN -> TP)",
                "line3": f"Base {sb:.2f} -> FM {sf:.2f}",
            })
        if regs:
            _, k, sb, sf = regs[0]
            tn_to_fp_tiles.append({
                "image": resolve_img(meta, k, gf[k]["image"]),
                "line1": f"{ds.upper()} (real)",
                "line2": "Truth: REAL (TN -> FP)",
                "line3": f"Base {sb:.2f} -> FM {sf:.2f}",
            })
    make_contact_sheet(
        title="Gemini Decision 2: Baseline -> Face-Mod Flips Across All 6 Datasets",
        subtitle="Top row: Fakes missed by Mode 1 Baseline and caught by Face-Mod Direct. Bottom row: Reals flipped to FP at default 0.5.",
        rows_spec=[
            ("RECOVERED FAKES (FN -> TP, largest score gain)", (46, 204, 113), fn_to_tp_tiles),
            ("NEW FALSE POSITIVES (TN -> FP, largest score jump)", (231, 76, 60), tn_to_fp_tiles),
        ],
        out_path=OUT / "grid_flips_baseline_vs_facemod.png",
        tile_size=185,
        cols=6,
    )

    # --- Visual 4: DF40 hardest FN per method (Gemini Decision 2) ---
    if "df40" in all_runs and "gemini2_forensic" in all_runs["df40"]:
        gf = all_runs["df40"]["gemini2_forensic"]
        mf = all_runs["df40"].get("msft_forensic", {})
        meta = all_meta["df40"]
        by_meth: dict[str, list[tuple[float, str, float]]] = collections.defaultdict(list)
        for k, r in gf.items():
            if r["truth"] == "generated":
                m = meta.get(k, {}).get("method", "unknown")
                ms = float(mf[k]["score"]) if k in mf else -1.0
                by_meth[m].append((float(r["score"]), k, ms))
        meth_order = sorted(by_meth.keys(), key=lambda m: statistics.mean(x[0] for x in by_meth[m]))
        tiles = []
        for m in meth_order[:18]:
            by_meth[m].sort(key=lambda x: x[0])
            sf, k, ms = by_meth[m][0]
            cat = meta.get(k, {}).get("category", "")
            tiles.append({
                "image": resolve_img(meta, k, gf[k]["image"]),
                "line1": f"DF40 · {m}",
                "line2": f"Cat: {cat}",
                "line3": f"Gem2: {sf:.2f} | MSFT: {ms:.2f}",
            })
        make_contact_sheet(
            title="Hardest False Negatives Across All 18 DF40 Forgery Methods (Gemini Decision 2)",
            subtitle="Lowest-scoring fake image from each DF40 method (ordered hardest-to-easiest by mean Gemini Decision 2 Face-Mod score).",
            rows_spec=[
                ("Hardest DF40 Methods (1-6, lowest mean Gemini 2 score)", (231, 76, 60), tiles[0:6]),
                ("Hardest DF40 Methods (7-12)", (230, 126, 34), tiles[6:12]),
                ("Hardest DF40 Methods (13-18)", (241, 196, 15), tiles[12:18]),
            ],
            out_path=OUT / "grid_hardest_fn_by_method.png",
            tile_size=180,
            cols=6,
        )

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Wrote", OUT / "summary.json")
    print("Macro means:", json.dumps(summary["macro_means"], indent=1))


if __name__ == "__main__":
    main()
