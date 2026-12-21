#!/usr/bin/env python3
"""Collect the OOD ladder into one table and two figures (KOOPMAN.md, section 5).

Reads <experiment_dir>/eval/test_<tag>/results.json for each tag (level 0 = test_idrefit if it
exists, else test) and writes <experiment_dir>/eval/ood/:

    ood_summary.md / .json     shift per level; R^2(1), R^2(8), R^2(32), R^2(128) and the useful
                               horizon k* per level and model (mean ± std over seeds)
    ood_r2_vs_k.png            R^2(k) per level, one panel per level
    ood_horizon_vs_shift.png   useful horizon k* against the Frechet shift of z

    python scripts/koopman/ood_summary.py configs/koopman/gptoss20b.yaml \\
        --tags numina_high numina_t1 mmlu numina_ref tinystories

``--prefix gen_`` reads eval/test_gen_<tag> (level 0 = test_gen_idrefit or test_gen_id) and writes
eval/ood_gen/: the same ladder scored on tokens after the prompt only.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from koopman.config import add_config_args, load_koopman_config  # noqa: E402
from koopman.ood import aggregate_seeds, format_mean_std  # noqa: E402

LABELS = {
    "id": "0: NuminaMath (in-distribution)",
    "numina_high": "1: high reasoning effort",
    "numina_t1": "1: temperature 1.0",
    "mmlu": "2: MMLU",
    "numina_ref": "3: reference solutions",
    "tinystories": "4: TinyStories",
}
DEFAULT_MODELS = ["direct_mlp", "mlp_h512_H1", "mlp_h512_H32", "edmd_rff2048", "dmd", "persistence"]
KS = [1, 2, 4, 8, 16, 32, 64, 128]


def _num(v):
    if isinstance(v, str):
        try:
            return float(v)  # "inf" / "nan" were stringified in results.json
        except ValueError:
            return None
    return v


def load_level(eval_dir: Path) -> dict:
    with open(eval_dir / "results.json") as f:
        res = json.load(f)
    models = res["models"]
    for r in models.values():
        r["r2_onestep_allpairs"] = _num(r.get("r2_onestep_allpairs"))
        for row in r["horizon"].values():
            row["r2"] = _num(row.get("r2"))
    thr = res["meta"].get("useful_r2", 0.5)
    groups = {g["group"]: g for g in aggregate_seeds(models, KS, thr)}
    return {"meta": res["meta"], "groups": groups}


def pick_koopman(groups: dict) -> str | None:
    best, score = None, -math.inf
    for name, g in groups.items():
        if g.get("family") == "deep_koopman" and g.get("r2_k32") is not None and g["r2_k32"] > score:
            best, score = name, g["r2_k32"]
    return best


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--tags", nargs="+", default=["numina_high", "numina_t1", "mmlu", "numina_ref", "tinystories"])
    p.add_argument("--prefix", default="", help="prefix of the eval tags, e.g. gen_ for prompt-excluded evals")
    p.add_argument("--models", nargs="*", default=None,
                   help="seed groups to show (default: best deep Koopman on level 0 by R^2(32), its refitK "
                        "version, and " + ", ".join(DEFAULT_MODELS) + ")")
    args = p.parse_args(argv)
    cfg = load_koopman_config(args.config, args.overrides)
    ev = Path(cfg.experiment_dir) / "eval"
    split = cfg.eval.split

    levels: list[tuple[str, dict]] = []
    id_dir = ev / f"{split}_{args.prefix}idrefit"
    if not (id_dir / "results.json").exists():
        id_dir = ev / (f"{split}_{args.prefix}id" if args.prefix else split)
    levels.append(("id", load_level(id_dir)))
    for t in args.tags:
        d = ev / f"{split}_{args.prefix}{t}"
        if (d / "results.json").exists():
            levels.append((t, load_level(d)))
        else:
            print(f"[ood_summary] missing {d}/results.json, skipped")

    groups0 = levels[0][1]["groups"]
    models = args.models
    if not models:
        kp = pick_koopman(groups0)
        models = ([kp] if kp else []) + ([f"refitK_{kp}"] if kp and f"refitK_{kp}" in groups0 else [])
        models += [m for m in DEFAULT_MODELS if m in groups0]
        models += [f"refitK_{m}" for m in ("edmd_rff2048",) if f"refitK_{m}" in groups0]

    out = ev / ("ood" + (f"_{args.prefix.strip('_')}" if args.prefix else ""))
    out.mkdir(parents=True, exist_ok=True)
    label = lambda t: LABELS.get(t, t)  # noqa: E731

    lines = ["# Koopman forecasting under distribution shift", "",
             "Frozen RET encoder and forecasters (fitted on level 0 only). Values are mean ± std over seeds where "
             "several exist. `refitK_*` = K refit on 200 documents of the same level, lifting unchanged.", "",
             ("Scored on tokens after the prompt only." if levels[0][1]["meta"].get("exclude_prompt") else
              "**Prompt tokens are scored too**: the fixed chat header is easy to predict and is a larger share of "
              "short documents, which inflates the levels with short documents."), "",
             "R² is relative to each level's own variance, so compare levels with the error tables at the end.", "",
             "## Shift of the z distribution from training", "",
             "| level | docs | tokens | Fréchet/d | Mahalanobis/d |", "|---|---|---|---|---|"]
    for t, L in levels:
        m, s = L["meta"], L["meta"].get("shift") or {}
        f = lambda v, dg: f"{v:.{dg}f}" if isinstance(v, (int, float)) else "–"  # noqa: E731
        lines.append(f"| {label(t)} | {m.get('num_docs')} | {m.get('num_tokens')} | {f(s.get('frechet'), 4)} | "
                     f"{f(s.get('mahalanobis'), 3)} |")

    metrics = [("r2_onestep_allpairs", "R²(1), all pairs", 3), ("r2_k8", "R²(8)", 3), ("r2_k32", "R²(32)", 3),
               ("r2_k128", "R²(128)", 3), ("useful_horizon", f"useful horizon k* (R² ≥ {cfg.eval.useful_r2:g})", 1)]
    for key, title, dg in metrics:
        lines += ["", f"## {title}", "", "| level | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
        for t, L in levels:
            cells = []
            for mname in models:
                g = L["groups"].get(mname)
                cells.append(format_mean_std(g.get(key), g.get(key + "_std"), dg) if g else "–")
            lines.append(f"| {label(t)} | " + " | ".join(cells) + " |")
    for k in (8, 32):
        lines += ["", f"## squared error at k={k}, relative to the same model on level 0", "",
                  "| level | " + " | ".join(models) + " |", "|---|" + "---|" * len(models)]
        for t, L in levels:
            cells = []
            for mname in models:
                e = (L["groups"].get(mname) or {}).get(f"mse_k{k}")
                e0 = (groups0.get(mname) or {}).get(f"mse_k{k}")
                cells.append(f"{e / e0:.2f}×" if e is not None and e0 else "–")
            lines.append(f"| {label(t)} | " + " | ".join(cells) + " |")
    (out / "ood_summary.md").write_text("\n".join(lines) + "\n")
    with open(out / "ood_summary.json", "w") as fjs:
        json.dump({"models": models, "levels": [
            {"tag": t, "label": label(t), "meta": L["meta"],
             "groups": {m: L["groups"].get(m) for m in models}} for t, L in levels]},
            fjs, indent=2, default=lambda v: str(v))
    print("\n".join(lines))

    # --- figures ---------------------------------------------------------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {}
    palette = ["tab:green", "tab:olive", "tab:purple", "tab:orange", "tab:brown", "tab:cyan", "tab:blue", "black"]
    for i, mname in enumerate(models):
        colors[mname] = palette[i % len(palette)]

    n = len(levels)
    cols = min(3, n)
    rows = math.ceil(n / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 3.6 * rows), sharey=True, squeeze=False)
    for ax, (t, L) in zip(axes.flat, levels):
        for mname in models:
            g = L["groups"].get(mname)
            if not g:
                continue
            ks = [k for k in KS if g.get(f"r2_k{k}") is not None]
            ys = [g[f"r2_k{k}"] for k in ks]
            sd = [g.get(f"r2_k{k}_std") or 0.0 for k in ks]
            ls = ":" if mname.startswith("refitK_") else ("--" if mname == "persistence" else "-")
            ax.plot(ks, ys, ls=ls, marker="o", ms=3, color=colors[mname], label=mname)
            ax.fill_between(ks, [y - s for y, s in zip(ys, sd)], [y + s for y, s in zip(ys, sd)],
                            color=colors[mname], alpha=0.15, lw=0)
        sh = (L["meta"].get("shift") or {}).get("frechet")
        ax.set_title(label(t) + (f"\nFréchet/d = {sh:.3f}" if isinstance(sh, (int, float)) else ""), fontsize=9)
        ax.set_xscale("log", base=2)
        ax.set_ylim(-0.5, 1.0)
        ax.axhline(0, color="gray", lw=0.6)
        ax.grid(alpha=0.3)
        ax.set_xlabel("tokens ahead, k")
    for ax in axes.flat[n:]:
        ax.axis("off")
    axes[0][0].set_ylabel("R² of predicted z")
    handles, labels_ = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels_, loc="lower center", ncol=min(4, len(models)), fontsize=8, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(out / "ood_r2_vs_k.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for mname in models:
        pts = []
        for t, L in levels:
            g = L["groups"].get(mname)
            sh = (L["meta"].get("shift") or {}).get("frechet")
            h = g.get("useful_horizon") if g else None
            if isinstance(sh, (int, float)) and isinstance(h, (int, float)) and math.isfinite(h) and h > 0:
                pts.append((sh, h, t))
        if not pts:
            continue
        pts.sort()
        ls = ":" if mname.startswith("refitK_") else ("--" if mname == "persistence" else "-")
        ax.plot([q[0] for q in pts], [q[1] for q in pts], ls=ls, marker="o", color=colors[mname], label=mname)
    for t, L in levels:
        sh = (L["meta"].get("shift") or {}).get("frechet")
        if isinstance(sh, (int, float)):
            ax.axvline(sh, color="gray", lw=0.5, ls=":")
            ax.text(sh, 0.02, t, transform=ax.get_xaxis_transform(), fontsize=7, rotation=90, color="gray",
                    ha="right", va="bottom")
    ax.set_xlabel("shift of the z distribution from training (Fréchet / d)")
    ax.set_ylabel(f"useful horizon k* (tokens, R² ≥ {cfg.eval.useful_r2:g})")
    ax.set_yscale("log", base=2)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "ood_horizon_vs_shift.png", dpi=170)
    plt.close(fig)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
