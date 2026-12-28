#!/usr/bin/env python3
"""Cross-dataset face-modification evaluation, error analysis, and visual contact-sheet generator."""
from __future__ import annotations

import collections
import json
import math
import statistics
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

REPO = Path("/workspace/gendetect-xpost/gen-detect")
RES = REPO / "face-mod" / "results"
OUT = REPO / "face-mod" / "error-analysis"
OUT.mkdir(parents=True, exist_ok=True)

DATASETS = [
    ("hemg", "Hemg (Face-swap)", "", REPO / "data" / "deepfake-faces" / "images"),
    ("thinothw", "ThinothW (DF40+OF)", "thinothw-", REPO / "data" / "thinothw-deepfake-test" / "manifest.jsonl"),
    ("ffpp", "FF++ Face Cropped", "ffpp-", REPO / "data" / "ffpp-face-cropped" / "manifest.jsonl"),
    ("wilddeepfake", "WildDeepfake", "wilddeepfake-", REPO / "data" / "wilddeepfake-test" / "manifest.jsonl"),
    ("df40", "DF40 (18 methods)", "df40-", REPO / "data" / "df40-test-fast" / "manifest.jsonl"),
    ("ffhq", "FFHQ-FaceFusion (n=500)", "ffhq-", REPO / "data" / "ffhq-facefusion" / "manifest.jsonl"),
]

# Map (ds, run_key) -> folder name under RES
def run_dir(ds: str, prefix: str, key: str) -> Path:
    suffix = "pilot500" if ds == "ffhq" else "full"
    scale = "x1" if ds == "ffhq" else "x3"
    mapping = {
        "luna_baseline": f"{prefix}gpt-6-luna-baseline-{suffix}",
        "luna_forensic": f"{prefix}gpt-6-luna-forensic-binary-{suffix}",
        "luna_two_view": f"{prefix}gpt-6-luna-two_view-binary-{scale}-{suffix}",
        "gemini_baseline": f"{prefix}google_gemini-decision-1-baseline-{suffix}",
        "gemini_forensic": f"{prefix}google_gemini-decision-1-forensic-binary-direct-{suffix}",
        "jev_baseline": f"{prefix}typesafe_jev-latest-baseline-{suffix}",
        "jev_forensic": f"{prefix}typesafe_jev-latest-forensic-binary-direct-{suffix}",
    }
    return RES / mapping[key]


def load_manifest_meta(ds: str, mpath: Path) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    if mpath.is_file():
        for line in mpath.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            meta[r["image"]] = r
    return meta


def load_run(ds: str, prefix: str, key: str) -> dict[str, dict[str, Any]] | None:
    # Special case: Hemg luna_baseline is embedded in luna_forensic rows
    if ds == "hemg" and key == "luna_baseline":
        forensic = load_run(ds, prefix, "luna_forensic")
        if not forensic:
            return None
        out = {}
        for img, r in forensic.items():
            s = r.get("baseline_p_generated")
            p = r.get("baseline_pred")
            if s is None:
                continue
            out[img] = {
                "image": img,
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
        by[r["image"]] = r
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
    m = prf(tp, fp, fn, tn)
    m["threshold"] = round(thresh, 6)
    return m


def sweep(scores: list[float], labels: list[int]) -> dict[str, Any]:
    best = None
    best_nt = None  # non-trivial: fpr < 0.80
    low10 = None
    for t in sorted(set(scores)):
        m = eval_at(scores, labels, t)
        if best is None or m["f1"] > best["f1"]:
            best = m
        if m["fpr"] < 0.80 and (best_nt is None or m["f1"] > best_nt["f1"]):
            best_nt = m
        if m["fpr"] <= 0.10 + 1e-12 and (low10 is None or m["f1"] > low10["f1"]):
            low10 = m
    return {"best_f1": best, "best_f1_nontrivial": best_nt, "f1_fpr_le_0_10": low10}


def summarize_rows(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    imgs = sorted(rows)
    labels = [1 if rows[i]["truth"] == "generated" else 0 for i in imgs]
    scores = [float(rows[i]["score"]) for i in imgs]
    tp = fp = fn = tn = 0
    for i, y in zip(imgs, labels):
        pred = 1 if rows[i]["predicted"] == "generated" else 0
        if y == 1 and pred == 1:
            tp += 1
        elif y == 0 and pred == 1:
            fp += 1
        elif y == 1 and pred == 0:
            fn += 1
        else:
            tn += 1
    lats = [r["latency_ms"] for r in rows.values() if r.get("latency_ms") is not None]
    cost = sum(float(r.get("cost") or 0.0) for r in rows.values())
    sw = sweep(scores, labels)
    auc = auroc(scores, labels)
    return {
        "n": len(imgs),
        "argmax": prf(tp, fp, fn, tn),
        "auroc": round(auc, 4) if auc is not None else None,
        **sw,
        "latency_ms_median": round(statistics.median(lats)) if lats else None,
        "cost_usd": round(cost, 4),
    }


def rank_normalize(vals: list[float]) -> list[float]:
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg / max(1, n - 1)
        i = j + 1
    return ranks


def build_luna_ensemble(f_rows: dict[str, dict[str, Any]], tv_rows: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    imgs = sorted(set(f_rows) & set(tv_rows))
    rf = rank_normalize([float(f_rows[i]["score"]) for i in imgs])
    rt = rank_normalize([float(tv_rows[i]["score"]) for i in imgs])
    out = {}
    for idx, img in enumerate(imgs):
        s = 0.5 * (rf[idx] + rt[idx])
        out[img] = {
            "image": img,
            "truth": f_rows[img]["truth"],
            "score": s,
            "predicted": "generated" if s >= 0.5 else "authentic",
            "latency_ms": None,
            "cost": float(f_rows[img].get("cost") or 0.0) + float(tv_rows[img].get("cost") or 0.0),
        }
    return out


def compute_sharpness(path: str) -> float:
    with Image.open(path) as im:
        g = np.asarray(im.convert("L"), dtype=np.float32)
    # 4-neighbor discrete Laplacian variance
    lap = -4.0 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(np.var(lap))


def flip_analysis(base: dict[str, dict[str, Any]], fm: dict[str, dict[str, Any]]) -> dict[str, int]:
    imgs = sorted(set(base) & set(fm))
    c = collections.Counter()
    for img in imgs:
        y = base[img]["truth"] == "generated"
        pb = base[img]["predicted"] == "generated"
        pf = fm[img]["predicted"] == "generated"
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


def load_font(size: int) -> ImageFont.ImageFont:
    for p in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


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
    f_title = load_font(22)
    f_sub = load_font(13)
    f_row = load_font(15)
    f_lbl = load_font(12)
    f_lbl_sm = load_font(11)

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
                    # center crop to square then resize
                    w, h = im.size
                    m = min(w, h)
                    im = im.crop(((w - m) // 2, (h - m) // 2, (w + m) // 2, (h + m) // 2))
                    im = im.resize((tile_size, tile_size), Image.LANCZOS)
                canvas.paste(im, (x, y))
            except Exception:
                draw.rectangle([x, y, x + tile_size, y + tile_size], fill=(60, 40, 40))

            # thin colored border around image
            draw.rectangle([x, y, x + tile_size - 1, y + tile_size - 1], outline=accent, width=2)
            # label box below image
            draw.rectangle([x, y + tile_size, x + tile_size - 1, y + tile_size + label_h - 2], fill=(28, 31, 38))
            draw.text((x + 5, y + tile_size + 4), item["line1"][:30], fill=(238, 240, 244), font=f_lbl)
            draw.text((x + 5, y + tile_size + 21), item["line2"][:34], fill=(185, 195, 210), font=f_lbl_sm)
            draw.text((x + 5, y + tile_size + 36), item["line3"][:34], fill=accent, font=f_lbl_sm)

        y += cell_h

    canvas.save(out_path, format="PNG", optimize=True)


def main() -> None:
    all_runs: dict[str, dict[str, dict[str, dict[str, Any]]]] = {}
    all_meta: dict[str, dict[str, dict[str, Any]]] = {}
    summary: dict[str, Any] = {
        "datasets": {},
        "flips": {},
        "per_method": {},
        "sharpness": {},
        "threshold_transfer": {},
    }

    run_keys = [
        "luna_baseline",
        "luna_forensic",
        "luna_two_view",
        "gemini_baseline",
        "gemini_forensic",
        "jev_baseline",
        "jev_forensic",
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

    # Flip analysis
    for ds in summary["datasets"]:
        summary["flips"][ds] = {}
        for name, bk, fk in [
            ("gemini", "gemini_baseline", "gemini_forensic"),
            ("luna", "luna_baseline", "luna_forensic"),
            ("jev", "jev_baseline", "jev_forensic"),
        ]:
            if bk in all_runs[ds] and fk in all_runs[ds]:
                summary["flips"][ds][name] = flip_analysis(all_runs[ds][bk], all_runs[ds][fk])

    # Per-method breakdowns for df40, ffpp, thinothw
    for ds in ("df40", "ffpp", "thinothw"):
        if ds not in all_runs or not all_meta[ds]:
            continue
        meta = all_meta[ds]
        methods = sorted({m.get("method") for m in meta.values() if m.get("method") and m.get("truth") == "generated"})
        if not methods:
            continue
        pm: dict[str, Any] = {"by_method": {}, "by_category": {}}
        for rk in ("gemini_baseline", "gemini_forensic", "luna_forensic", "luna_ensemble", "jev_forensic"):
            if rk not in all_runs[ds]:
                continue
            rows = all_runs[ds][rk]
            real_imgs = [img for img, r in rows.items() if r["truth"] == "authentic"]
            real_scores = [float(rows[i]["score"]) for i in real_imgs]
            # threshold at 10% FPR on reals
            t10 = sorted(real_scores)[int(math.floor(0.90 * len(real_scores)))] if real_scores else 0.5
            for meth in methods:
                f_imgs = [img for img, r in rows.items() if r["truth"] == "generated" and meta.get(img, {}).get("method") == meth]
                if not f_imgs:
                    continue
                f_scores = [float(rows[i]["score"]) for i in f_imgs]
                auc = auroc(f_scores + real_scores, [1] * len(f_scores) + [0] * len(real_scores))
                rec_arg = sum(1 for i in f_imgs if rows[i]["predicted"] == "generated") / len(f_imgs)
                rec_10 = sum(1 for s in f_scores if s >= t10) / len(f_scores)
                cat = meta[f_imgs[0]].get("category", "")
                pm["by_method"].setdefault(meth, {"n": len(f_imgs), "category": cat})[rk] = {
                    "auroc": round(auc, 4) if auc is not None else None,
                    "recall_argmax": round(rec_arg, 4),
                    "recall_fpr10": round(rec_10, 4),
                    "mean_score": round(statistics.mean(f_scores), 4),
                }
            # By category (for DF40)
            cats = sorted({meta[i].get("category") for i in rows if rows[i]["truth"] == "generated" and meta.get(i, {}).get("category")})
            for cat in cats:
                f_imgs = [img for img, r in rows.items() if r["truth"] == "generated" and meta.get(img, {}).get("category") == cat]
                f_scores = [float(rows[i]["score"]) for i in f_imgs]
                auc = auroc(f_scores + real_scores, [1] * len(f_scores) + [0] * len(real_scores))
                rec_arg = sum(1 for i in f_imgs if rows[i]["predicted"] == "generated") / len(f_imgs)
                rec_10 = sum(1 for s in f_scores if s >= t10) / len(f_scores)
                pm["by_category"].setdefault(cat, {"n": len(f_imgs)})[rk] = {
                    "auroc": round(auc, 4) if auc is not None else None,
                    "recall_argmax": round(rec_arg, 4),
                    "recall_fpr10": round(rec_10, 4),
                }
        summary["per_method"][ds] = pm

    # Cross-dataset threshold transfer (Gemini forensic & Luna forensic)
    for rk in ("gemini_forensic", "luna_forensic"):
        tt: dict[str, Any] = {}
        avail = [ds for ds in summary["datasets"] if rk in all_runs[ds]]
        for src in avail:
            src_best_t = summary["datasets"][src]["runs"][rk]["best_f1_nontrivial"]["threshold"]
            src_10_t = summary["datasets"][src]["runs"][rk]["f1_fpr_le_0_10"]["threshold"]
            tt[src] = {"t_best_f1": src_best_t, "t_fpr10": src_10_t, "targets": {}}
            for tgt in avail:
                rows = all_runs[tgt][rk]
                imgs = sorted(rows)
                labels = [1 if rows[i]["truth"] == "generated" else 0 for i in imgs]
                scores = [float(rows[i]["score"]) for i in imgs]
                tt[src]["targets"][tgt] = {
                    "at_src_best_f1": eval_at(scores, labels, src_best_t),
                    "at_src_fpr10": eval_at(scores, labels, src_10_t),
                }
        summary["threshold_transfer"][rk] = tt

    # Sharpness-shortcut check across every dataset
    for ds in summary["datasets"]:
        if "gemini_forensic" not in all_runs[ds]:
            continue
        rows = all_runs[ds]["gemini_forensic"]
        imgs = sorted(rows)
        sh = {img: compute_sharpness(img) for img in imgs}
        med = statistics.median(sh.values())
        real_sh = [sh[i] for i in imgs if rows[i]["truth"] == "authentic"]
        fake_sh = [sh[i] for i in imgs if rows[i]["truth"] == "generated"]
        sh_auc = auroc([sh[i] for i in imgs], [1 if rows[i]["truth"] == "generated" else 0 for i in imgs])
        blurry = [i for i in imgs if sh[i] <= med]
        sharp = [i for i in imgs if sh[i] > med]
        ds_sh: dict[str, Any] = {
            "median_laplacian_var": round(med, 2),
            "real_median_sharpness": round(statistics.median(real_sh), 2),
            "fake_median_sharpness": round(statistics.median(fake_sh), 2),
            "sharpness_only_auroc": round(sh_auc, 4) if sh_auc is not None else None,
            "models": {},
        }
        for rk in ("gemini_forensic", "luna_forensic", "luna_ensemble", "jev_forensic"):
            if rk not in all_runs[ds]:
                continue
            r2 = all_runs[ds][rk]
            b_auc = auroc([float(r2[i]["score"]) for i in blurry], [1 if r2[i]["truth"] == "generated" else 0 for i in blurry])
            s_auc = auroc([float(r2[i]["score"]) for i in sharp], [1 if r2[i]["truth"] == "generated" else 0 for i in sharp])
            ds_sh["models"][rk] = {
                "blurry_half_auroc": round(b_auc, 4) if b_auc is not None else None,
                "sharp_half_auroc": round(s_auc, 4) if s_auc is not None else None,
            }
        summary["sharpness"][ds] = ds_sh

    # ---------------- Contact Sheet 1: TP / FP / FN / TN (Gemini) ----------------
    ds_order = [d for d in ("hemg", "thinothw", "ffpp", "wilddeepfake", "df40") if d in all_runs and "gemini_forensic" in all_runs[d]]
    tp_items, fp_items, fn_items, tn_items = [], [], [], []
    for ds in ds_order:
        gb = all_runs[ds]["gemini_baseline"]
        gf = all_runs[ds]["gemini_forensic"]
        meta = all_meta[ds]
        imgs = sorted(set(gb) & set(gf))
        cands = {"TP": [], "FP": [], "FN": [], "TN": []}
        for img in imgs:
            y = gf[img]["truth"] == "generated"
            p = gf[img]["predicted"] == "generated"
            sf = float(gf[img]["score"])
            sb = float(gb[img]["score"])
            meth = meta.get(img, {}).get("method", "")
            rec = (sf, sb, img, meth)
            if y and p:
                cands["TP"].append(rec)
            elif (not y) and p:
                cands["FP"].append(rec)
            elif y and (not p):
                cands["FN"].append(rec)
            else:
                cands["TN"].append(rec)
        # Pick high-confidence clear representative for each cell
        def pick(lst, high=True):
            if not lst:
                return None
            lst.sort(key=lambda x: x[0], reverse=high)
            # pick 2nd or 3rd most extreme to avoid degenerate blank/corrupt edge cases
            return lst[min(2, len(lst) - 1)]

        for bucket, high, dest in [
            ("TP", True, tp_items),
            ("FP", True, fp_items),
            ("FN", False, fn_items),
            ("TN", False, tn_items),
        ]:
            x = pick(cands[bucket], high=high)
            if x:
                sf, sb, img, meth = x
                tag = f"{ds}" + (f" · {meth}" if meth and meth != "real" else "")
                truth_s = "FAKE" if bucket in ("TP", "FN") else "REAL"
                dest.append({
                    "image": img,
                    "line1": tag,
                    "line2": f"Truth: {truth_s} | Base: {sb:.2f}",
                    "line3": f"Face-Mod: {sf:.2f} ({bucket})",
                })

    make_contact_sheet(
        title="Gemini Decision 1 (Face-Mod Direct) — TP / FP / FN / TN Across Benchmarks",
        subtitle="One representative example per dataset (Hemg, ThinothW, FF++ Cropped, WildDeepfake, DF40). Scores are P(deepfake).",
        rows_spec=[
            ("TRUE POSITIVES (TP) — Fake correctly caught by Face-Mod", (46, 204, 113), tp_items),
            ("FALSE POSITIVES (FP) — Real photo over-flagged as deepfake", (243, 156, 18), fp_items),
            ("FALSE NEGATIVES (FN) — Deepfake missed by Face-Mod", (231, 76, 60), fn_items),
            ("TRUE NEGATIVES (TN) — Real photo correctly cleared", (52, 152, 219), tn_items),
        ],
        out_path=OUT / "grid_tp_fp_fn_tn_gemini.png",
        cols=len(ds_order),
    )

    # ---------------- Contact Sheet 2: Baseline vs Face-Mod Flips ----------------
    def collect_flips(bk: str, fk: str, want_fn_to_tp: bool) -> list[dict[str, Any]]:
        out = []
        for ds in ds_order:
            if bk not in all_runs[ds] or fk not in all_runs[ds]:
                continue
            b = all_runs[ds][bk]
            f = all_runs[ds][fk]
            meta = all_meta[ds]
            cands = []
            for img in sorted(set(b) & set(f)):
                y = f[img]["truth"] == "generated"
                pb = b[img]["predicted"] == "generated"
                pf = f[img]["predicted"] == "generated"
                sb = float(b[img]["score"])
                sf = float(f[img]["score"])
                if want_fn_to_tp and y and (not pb) and pf:
                    cands.append((sf - sb, sf, sb, img, meta.get(img, {}).get("method", "")))
                elif (not want_fn_to_tp) and (not y) and (not pb) and pf:
                    cands.append((sf - sb, sf, sb, img, meta.get(img, {}).get("method", "")))
            if cands:
                cands.sort(key=lambda x: x[0], reverse=True)
                diff, sf, sb, img, meth = cands[min(1, len(cands) - 1)]
                tag = f"{ds}" + (f" · {meth}" if meth and meth != "real" else "")
                out.append({
                    "image": img,
                    "line1": tag,
                    "line2": f"Truth: {'FAKE' if want_fn_to_tp else 'REAL'} | Base: {sb:.2f}",
                    "line3": f"Face-Mod: {sf:.2f} (+{diff:.2f})",
                })
        return out

    make_contact_sheet(
        title="Baseline vs Face-Mod Flips — Recoveries (FN -> TP) & Regressions (TN -> FP)",
        subtitle="Largest score jumps across datasets for Gemini Decision 1 (Direct) and GPT-6 Luna (Forensic).",
        rows_spec=[
            ("Gemini FN -> TP (Baseline missed fake, Face-Mod caught it)", (46, 204, 113), collect_flips("gemini_baseline", "gemini_forensic", True)),
            ("Gemini TN -> FP (Baseline cleared real, Face-Mod over-flagged)", (243, 156, 18), collect_flips("gemini_baseline", "gemini_forensic", False)),
            ("Luna FN -> TP (Baseline missed fake, Face-Mod caught it)", (39, 174, 96), collect_flips("luna_baseline", "luna_forensic", True)),
            ("Luna TN -> FP (Baseline cleared real, Face-Mod over-flagged)", (230, 126, 34), collect_flips("luna_baseline", "luna_forensic", False)),
        ],
        out_path=OUT / "grid_flips_baseline_vs_facemod.png",
        cols=len(ds_order),
    )

    # ---------------- Contact Sheet 3: Hardest False Negatives by Method ----------------
    hard_rows: list[tuple[str, tuple[int, int, int], list[dict[str, Any]]]] = []
    if "df40" in all_runs and "gemini_forensic" in all_runs["df40"]:
        gf = all_runs["df40"]["gemini_forensic"]
        lf = all_runs["df40"].get("luna_forensic", {})
        meta = all_meta["df40"]
        by_meth: dict[str, list[tuple[float, str, float]]] = collections.defaultdict(list)
        for img, r in gf.items():
            if r["truth"] == "generated":
                m = meta.get(img, {}).get("method", "unknown")
                ls = float(lf[img]["score"]) if img in lf else -1.0
                by_meth[m].append((float(r["score"]), img, ls))
        # Sort methods by hardest (lowest mean score)
        meth_order = sorted(by_meth.keys(), key=lambda m: statistics.mean(x[0] for x in by_meth[m]))
        tiles = []
        for m in meth_order[:18]:
            by_meth[m].sort(key=lambda x: x[0])
            sf, img, ls = by_meth[m][0]
            cat = meta.get(img, {}).get("category", "")
            tiles.append({
                "image": img,
                "line1": f"DF40 · {m}",
                "line2": f"Cat: {cat}",
                "line3": f"Gem: {sf:.2f} | Luna: {ls:.2f}",
            })
        hard_rows = [
            ("Hardest DF40 Methods (1–6, lowest mean Gemini score)", (231, 76, 60), tiles[0:6]),
            ("Hardest DF40 Methods (7–12)", (230, 126, 34), tiles[6:12]),
            ("Hardest DF40 Methods (13–18)", (241, 196, 15), tiles[12:18]),
        ]
        make_contact_sheet(
            title="Hardest False Negatives Across All 18 DF40 Forgery Methods",
            subtitle="Lowest-scoring fake image from each DF40 method (ordered hardest-to-easiest by mean Gemini Face-Mod score).",
            rows_spec=hard_rows,
            out_path=OUT / "grid_hardest_fn_by_method.png",
            tile_size=180,
            cols=6,
        )

    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Wrote", OUT / "summary.json")
    print("Datasets summarized:", list(summary["datasets"].keys()))


if __name__ == "__main__":
    main()
