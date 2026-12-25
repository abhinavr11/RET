#!/usr/bin/env python3
"""Fit B in g_{t+1} = K g_t + B u_t and analyse reachability (KOOPMAN.md, section 6, step 2).

K, the lifting and the readout stay exactly as trained on unsteered text. Reads
<experiment_dir>/control/z/{fit,eval} (steer_excite.py) and writes to <experiment_dir>/control/:

    control.pt                  B and the settings steer_closed_loop.py needs
    control_fit.md / .json      results
    steering_response.png       measured / predicted steering effect against the horizon k
    reachable_directions.png    how many directions of z can be pushed, against the noise level

    python scripts/koopman/fit_control.py configs/koopman/gptoss20b.yaml
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from koopman.config import add_config_args, load_koopman_config  # noqa: E402
from koopman.control import (MultistepFit, SteeredSplit, evaluate_control, impulse_response, linear_parts,  # noqa: E402
                             load_assigner, mode_controllability, multistep_moments, natural_stats, onestep_moments,
                             output_gramian, random_signs, reach_spectrum, solve_onestep, transition_energy)
from koopman.data import open_split  # noqa: E402
from koopman.forecasters import load_forecaster  # noqa: E402

logger = logging.getLogger("fit_control")

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"


def style(ax) -> None:
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)


def reference_line(ax, y: float, label: str) -> None:
    ax.axhline(y, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.annotate(label, (1.0, y), xycoords=("axes fraction", "data"), xytext=(0, 4), textcoords="offset points",
                ha="right", fontsize=8.5, color=MUTED)


def plot_response(ev: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [(int(k), v) for k, v in ev["models"]["multistep"]["slope"].items() if v]
    if not rows:
        return
    ks = [k for k, _ in rows]
    fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
    style(ax)
    ax.fill_between(ks, [v[1] for _, v in rows], [v[2] for _, v in rows], color=BLUE, alpha=0.12, lw=0)
    ax.plot(ks, [v[0] for _, v in rows], color=BLUE, lw=2, marker="o", ms=7, mec="white", mew=1.5)
    reference_line(ax, 1.0, "1.0 = exactly as predicted")
    ax.axhline(0, color=GRID, lw=1)
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks, [str(k) for k in ks])
    ax.set_xlabel("tokens after the edit starts, k", color=INK)
    ax.set_ylabel("measured / predicted steering effect", color=INK)
    ax.set_title("Does K carry the effect of steering forward?", loc="left", fontsize=11, color=INK)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def plot_reach(push: np.ndarray, null: np.ndarray, budget: float, T: int, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.arange(1, len(push) + 1)
    fig, ax = plt.subplots(figsize=(6.4, 4.0), constrained_layout=True)
    style(ax)
    ax.plot(x, push, color=BLUE, lw=2, marker="o", ms=5, mec="white", mew=1, label="behaviour directions")
    ax.plot(x, null, color=ORANGE, lw=2, label="noise level (sign-flipped inputs, 95%)")
    reference_line(ax, 1.0, "1 natural std")
    ax.set_ylim(bottom=0)
    ax.set_xlabel("direction of z, most to least reachable", color=INK)
    ax.set_ylabel("push in natural stds", color=INK)
    ax.set_title(f"Reachable in {T} tokens at edit size {budget:g}·‖h‖", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def fmt(v, digits: int = 2, pct: bool = False) -> str:
    if v is None:
        return "–"
    s = 100.0 if pct else 1.0
    u = "%" if pct else ""
    return f"{s * v[0]:.{digits}f}{u} [{s * v[1]:.{digits}f}, {s * v[2]:.{digits}f}]"


def find_model(cfg, given: str | None) -> Path:
    path = Path(given) if given else Path(cfg.experiment_dir) / "runs" / "N512_dense_linear_fixed_H32_s0" / "model.pt"
    if path.is_dir():
        path = path / "model.pt"
    if not path.exists():
        raise SystemExit(f"Koopman model not found: {path} (pass --model <run dir>)")
    return path


def json_clean(x):
    if isinstance(x, dict):
        return {str(k): json_clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [json_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return json_clean(x.tolist())
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else str(float(x))
    if isinstance(x, np.integer):
        return int(x)
    return x


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--control-dir", default=None, help="default: <experiment_dir>/control")
    p.add_argument("--model", default=None, help="Koopman run dir or model.pt (default: N512_dense_linear_fixed_H32_s0)")
    p.add_argument("--fit-horizon", type=int, default=16, help="rollout length used to fit B")
    p.add_argument("--ks", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32])
    p.add_argument("--reach-tokens", type=int, default=16, help="T of the reachability analysis")
    p.add_argument("--budget", type=float, default=0.25, help="edit size ||u|| (fraction of ||h||) for reachability")
    p.add_argument("--n-null", type=int, default=20)
    p.add_argument("--min-count", type=int, default=200, help="tokens a cluster needs in the transition analysis")
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)
    cfg = load_koopman_config(args.config, args.overrides)
    cdir = Path(args.control_dir) if args.control_dir else Path(cfg.experiment_dir) / "control"
    dev = args.device
    dirs = torch.load(cdir / "directions.pt", map_location="cpu", weights_only=False)
    nb = dirs["n_behaviour"]
    path = find_model(cfg, args.model)
    model, _ = load_forecaster(path, dev)
    K, C, idx = linear_parts(model)
    fit, ev = SteeredSplit(cdir / "z" / "fit"), SteeredSplit(cdir / "z" / "eval")
    logger.info("Model %s | fit: %d docs, %d tokens | eval: %d docs, %d tokens", path.parent.name, fit.num_docs,
                fit.num_tokens, ev.num_docs, ev.num_tokens)

    # --- fit B, and the same fits with sign-flipped inputs as the noise level ---
    signs = torch.cat([torch.ones(1, fit.num_docs, dtype=torch.float64), random_signs(args.n_null, fit.num_docs)])
    B1 = solve_onestep(onestep_moments(model, fit, device=dev), model.const_index, signs=signs)
    logger.info("One-step B fitted")
    mom = multistep_moments(model, fit, args.fit_horizon, device=dev)
    BH = MultistepFit(model, mom).solve(B1, signs)
    del mom
    B, nulls = BH[0], BH[1:]
    logger.info("Multi-step B fitted (H=%d)", args.fit_horizon)

    res = evaluate_control(model, {"multistep": B, "onestep": B1[0]}, ev, args.ks, n_behaviour=nb,
                           strengths=dirs["strengths"], main="multistep", device=dev)

    # --- effect of each direction: shift of z after holding it for T tokens at the budget, rms over z dims ---
    T = args.reach_tokens

    def held(Bx):
        return args.budget * impulse_response(K, C, Bx, T).sum(0).pow(2).mean(0).sqrt().cpu().numpy()

    push = held(B)
    push_null = np.stack([held(b) for b in nulls])
    noise = float(np.quantile(push_null, 0.95))

    # --- reachability ---
    nat_split = open_split(cfg.data.z_dir, cfg.eval.split, cfg.eval.max_docs, cfg.data.in_memory, "cpu")
    nat = natural_stats(model, nat_split, load_assigner(cfg, model.d, dev), lag=T, device=dev)
    W = output_gramian(K, C, B[:, :nb], T)
    spec = reach_spectrum(W, nat["cov"], args.budget, T)
    spec_null = np.quantile([reach_spectrum(output_gramian(K, C, b[:, :nb], T), nat["cov"], args.budget, T)
                             for b in nulls], 0.95, axis=0)
    trans = transition_energy(K, C, W, nat, T, min_count=args.min_count)
    modes = mode_controllability(K, B[:, :nb], idx, nat["states"], args.budget)

    # --- cost: how unlikely the steered text is for the unsteered model ---
    starts = np.concatenate([np.arange(o + max(P, 1), o + L) for o, L, P in
                             zip(ev.offsets, ev.lengths, ev.prompt_lengths)])
    prev = torch.from_numpy(starts - 1)
    un, nll = ev.u[prev].norm(dim=1), ev.nll[torch.from_numpy(starts)]
    cost = {"0": float(nll[un < 1e-6].mean())}
    lv = torch.tensor(dirs["strengths"])
    near = (un[:, None] - lv[None]).abs().argmin(1)
    for i, a in enumerate(dirs["strengths"]):
        sel = (un >= 1e-6) & (near == i)
        if bool(sel.any()):
            cost[f"{a:g}"] = float(nll[sel].mean())

    summary = {
        "model": str(path), "n_behaviour": nb, "n_random": dirs["n_random"], "fit_horizon": args.fit_horizon,
        "budget": args.budget, "reach_tokens": T, "response": res,
        "held_push": {"behaviour": push[:nb], "random": push[nb:], "noise_95": noise},
        "reach": {"push": spec, "noise_95": spec_null, "n_above_noise": int((spec > spec_null).sum()),
                  "n_above_1std": int(((spec > 1) & (spec > spec_null)).sum()), "d": model.d},
        "transitions": trans, "slow_modes": modes, "nll_by_strength": cost,
    }
    torch.save({"B": B.cpu(), "B_onestep": B1[0].cpu(), "model_path": str(path), "n_behaviour": nb, "budget": args.budget},
               cdir / "control.pt")
    with open(cdir / "control_fit.json", "w") as f:
        json.dump(json_clean(summary), f, indent=2)

    ks = [str(k) for k in res["ks"]]
    r = res["models"]
    lines = [
        "# Steering as a control input", "",
        f"g(z_{{t+1}}) = K g(z_t) + B u_t. K and the lifting are frozen ({path.parent.name}); only B is fitted, on "
        f"{fit.num_docs} randomly steered generations, and tested on {ev.num_docs} others. z is the clean macrostate: the "
        "encoder never sees the edit, only the text it causes. Brackets are 95% intervals over documents.", "",
        "## 1. Does K carry the effect of steering forward?", "",
        "Slope = measured / predicted effect k tokens later (1 = as predicted, 0 = no effect).", "",
        "| k | " + " | ".join(ks) + " |", "|---|" + "---|" * len(ks),
        "| slope, B fitted on rollouts | " + " | ".join(fmt(r["multistep"]["slope"][k]) for k in ks) + " |",
        "| slope, B fitted on one step | " + " | ".join(fmt(r["onestep"]["slope"][k]) for k in ks) + " |"]
    for s, v in res["subsets"].items():
        if s != "on":
            lines.append(f"| slope, {s} only | " + " | ".join(fmt(v["slope"][k]) for k in ks) + " |")
    lines += ["", "Drop in squared error on steered tokens, against ignoring the edit. It is small by nature: most of the "
              "error is sampling noise.", "",
              "| k | " + " | ".join(ks) + " |", "|---|" + "---|" * len(ks),
              "| edit as an input (B u) | " + " | ".join(fmt(res["input_gain"][k], 2, True) for k in ks) + " |",
              "| edit as a jump of z (K applied to the edited state) | "
              + " | ".join(fmt(res["seen_gain"][k], 2, True) for k in ks) + " |",
              "", f"## 2. What can be reached? (edit size {args.budget:g}·‖h‖, {T} tokens)", "",
              "| quantity | value |", "|---|---|",
              f"| shift of z from holding one behaviour direction (rms stds, mean / best) | {push[:nb].mean():.3f} / "
              f"{push[:nb].max():.3f} |",
              (f"| same for a random direction (mean / best) | {push[nb:].mean():.3f} / {push[nb:].max():.3f} |"
               if len(push) > nb else "| random directions | – |"),
              f"| noise level of these numbers (95%) | {noise:.3f} |",
              f"| directions of z reachable above noise | {summary['reach']['n_above_noise']} of {model.d} |",
              f"| of these, pushed by more than 1 natural std | {summary['reach']['n_above_1std']} |",
              f"| largest push (natural stds) | {spec[0]:.2f} (noise {spec_null[0]:.2f}) |"]
    if trans["spearman_energy"] is not None:
        lines += [f"| rank correlation, natural transition rate vs steering energy | {trans['spearman_energy']:.2f} |",
                  f"| rank correlation, natural transition rate vs plain distance | {trans['spearman_distance']:.2f} |"]
    lines += ["", "Slowest Koopman modes:", "", "| mode | timescale (tokens) | push per token (stds of the mode) |",
              "|---|---|---|"]
    lines += [f"| {i + 1} | {'∞' if math.isinf(m['timescale']) else format(m['timescale'], '.0f')} | "
              f"{m['push_per_token']:.3f} |" for i, m in enumerate(modes)]
    lines += ["", "## 3. Cost: NLL per token under the unsteered model", "",
              "| edit size (fraction of ‖h‖) | " + " | ".join(cost) + " |", "|---|" + "---|" * len(cost),
              "| NLL | " + " | ".join(f"{v:.2f}" for v in cost.values()) + " |"]
    text = "\n".join(lines) + "\n"
    (cdir / "control_fit.md").write_text(text)
    print("\n" + text)
    plot_response(res, cdir / "steering_response.png")
    plot_reach(spec[: min(2 * nb, model.d)], spec_null[: min(2 * nb, model.d)], args.budget, T, cdir / "reachable_directions.png")
    logger.info("Wrote %s", cdir / "control_fit.md")


if __name__ == "__main__":
    main()
