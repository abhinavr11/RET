#!/usr/bin/env python3
"""Steer z to chosen behaviour clusters with the fitted model (KOOPMAN.md, section 6, step 3).

For each target cluster the same prompts are continued under four conditions, all with ||u|| <= budget:

    none     no edit
    random   a random direction per prompt (one of the random control directions' span)
    vector   the usual steering vector: mean h of the target cluster minus the overall mean h, held constant
    mpc      feedback control: at every token, read z_t, plan T tokens ahead with K and B, apply the first input

Success is measured on the clean z of the generated text, which never contains the edit itself.
Needs control.pt from fit_control.py. Finished conditions are kept, so the job can be resubmitted.

    python scripts/koopman/steer_closed_loop.py configs/koopman/gptoss20b.yaml
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, Path(__file__).resolve().parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from export_z import batched  # noqa: E402
from fit_control import BLUE, INK, MUTED, ORANGE, fmt, json_clean, style  # noqa: E402

from koopman.config import add_config_args, load_koopman_config  # noqa: E402
from koopman.control import (KoopmanMPC, MPCPlanner, linear_parts, load_assigner, natural_stats, per_doc_sums,  # noqa: E402
                             pooled_mean, simulate_push, spearman, target_metrics, tune_gain)
from koopman.data import open_split  # noqa: E402
from koopman.forecasters import load_forecaster  # noqa: E402
from koopman.steering import (OpenLoop, encode_steered_docs, load_llm_and_encoder, make_prefixes,  # noqa: E402
                              resolve_sources, steered_generate, with_backoff)

logger = logging.getLogger("steer_closed_loop")


def make_plan(cfg, model, ctrl: dict, dirs: dict, args, device) -> dict:
    """Targets, controllers and predicted progress, computed before anything is generated."""
    nb, budget, T = ctrl["n_behaviour"], args.budget, args.plan_tokens
    K, C, _ = linear_parts(model)
    B = ctrl["B"].to(K)[:, :nb]
    split = open_split(cfg.data.z_dir, cfg.eval.split, cfg.eval.max_docs, cfg.data.in_memory, "cpu")
    nat = natural_stats(model, split, load_assigner(cfg, model.d, device), lag=T, device=device)
    occupancy = nat["count"] / nat["count"].sum()
    coeff = dirs["cluster_coeff"].to(K)
    usable = (occupancy >= args.min_occupancy) & (coeff.norm(dim=1) > 0)
    gains = MPCPlanner(K, C, B, T).gains()
    zeroF = torch.zeros(nb, model.N, dtype=K.dtype, device=K.device)
    cand = []
    for c in torch.nonzero(usable)[:, 0].tolist():
        target = nat["cluster_s"][c]
        w = target - nat["mean"]

        def progress(F, offset):
            shift = simulate_push(K, B, nat["states"], F, offset, budget, args.max_new, model.d)
            return float((shift[args.burn_in:] @ w).mean() / (w @ w))

        rho, F, offset = tune_gain(gains, target, nat["states"], budget)
        vec = budget * coeff[c] / coeff[c].norm()
        cand.append({"cluster": c, "occupancy": float(occupancy[c]), "target": target.cpu(), "rho": rho, "F": F.cpu(),
                     "offset": offset.cpu(), "vector": vec.cpu(), "pred_mpc": progress(F, offset),
                     "pred_vector": progress(zeroF, vec)})
    if not cand:
        raise SystemExit("No cluster is frequent enough to be a target (lower --min-occupancy)")
    cand.sort(key=lambda x: x["pred_mpc"])  # evenly spaced from least to most reachable
    pick = np.unique(np.linspace(0, len(cand) - 1, min(args.n_targets, len(cand))).round().astype(int))
    logger.info("%d candidate clusters, predicted progress %.2f to %.2f; using %d", len(cand), cand[0]["pred_mpc"],
                cand[-1]["pred_mpc"], len(pick))
    return {"targets": [cand[i] for i in pick]}


def plot_progress(rows: list[dict], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.0, 4.8), constrained_layout=True)
    style(ax)
    lo = hi = 0.0
    for key, color, label in (("mpc", BLUE, "Koopman feedback control"), ("vector", ORANGE, "constant steering vector")):
        x = np.array([r[f"pred_{key}"] for r in rows])
        y = np.array([r[key]["progress"] for r in rows])  # (n, 3): value and 95% interval
        ax.errorbar(x, y[:, 0], yerr=np.abs(y[:, 1:].T - y[:, 0]), fmt="o", ms=8, color=color, mec="white", mew=1.5,
                    elinewidth=1.5, label=label)
        lo, hi = min(lo, x.min(), y.min()), max(hi, x.max(), y.max())
    pad = 0.06 * (hi - lo + 1e-9)
    line = [lo - pad, hi + pad]
    ax.plot(line, line, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1, label="as predicted")
    ax.axhline(0, color="#e4e4e4", lw=1)
    ax.set_xlabel("progress to the target predicted by K and B", color=INK)
    ax.set_ylabel("measured progress in the generated text", color=INK)
    ax.set_title("Steering z to a target cluster (0 = unsteered, 1 = at the target)", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--control-dir", default=None, help="default: <experiment_dir>/control")
    p.add_argument("--n-targets", type=int, default=8)
    p.add_argument("--n-prompts", type=int, default=128)
    p.add_argument("--max-new", type=int, default=256)
    p.add_argument("--burn-in", type=int, default=16, help="tokens after steering starts that are not scored")
    p.add_argument("--plan-tokens", type=int, default=16, help="T, how far ahead the controller plans")
    p.add_argument("--budget", type=float, default=None, help="largest edit ||u|| (default: the one in control.pt)")
    p.add_argument("--min-occupancy", type=float, default=0.005)
    p.add_argument("--max-offset", type=int, default=384)
    p.add_argument("--max-prefix", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--encode-batch-size", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)
    if args.burn_in >= args.max_new:
        raise SystemExit("--burn-in must be smaller than --max-new")
    cfg = load_koopman_config(args.config, args.overrides)
    cdir = Path(args.control_dir) if args.control_dir else Path(cfg.experiment_dir) / "control"
    dev = args.device
    ctrl = torch.load(cdir / "control.pt", map_location="cpu", weights_only=False)
    dirs = torch.load(cdir / "directions.pt", map_location="cpu", weights_only=False)
    args.budget = float(ctrl["budget"] if args.budget is None else args.budget)
    model, _ = load_forecaster(ctrl["model_path"], dev)
    assigner = load_assigner(cfg, model.d, dev)

    # runs are only reused if B and every setting that affects them are unchanged
    settings = {k: v for k, v in vars(args).items() if k not in ("config", "control_dir", "device", "encode_batch_size")}
    key = hashlib.sha1(json.dumps(settings, sort_keys=True, default=str).encode() + ctrl["B"].numpy().tobytes()
                       + dirs["V"].numpy().tobytes()).hexdigest()[:10]
    run_dir = cdir / "closed_loop" / key
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "plan.pt").exists():
        plan = torch.load(run_dir / "plan.pt", map_location="cpu", weights_only=False)
    else:
        plan = make_plan(cfg, model, ctrl, dirs, args, dev)
        torch.save(plan, run_dir / "plan.pt")
    targets = plan["targets"]
    nb, r = dirs["n_behaviour"], dirs["V"].shape[1]

    def constant(vec: np.ndarray):  # (r,) or (prompts, r), held for the whole continuation
        full = np.broadcast_to(np.asarray(vec, dtype=np.float32), (args.n_prompts, r))
        return lambda idx: OpenLoop(np.repeat(full[idx][:, None], args.max_new, axis=1))

    conditions = {"none": (constant(np.zeros(r)), False)}
    if dirs["n_random"]:
        v = np.zeros((args.n_prompts, r))
        v[:, nb:] = np.random.default_rng(args.seed).normal(size=(args.n_prompts, dirs["n_random"]))
        conditions["random"] = (constant(args.budget * v / np.linalg.norm(v, axis=1, keepdims=True)), False)
    for t in targets:
        c = t["cluster"]
        conditions[f"vector_{c}"] = (constant(np.concatenate([t["vector"].numpy(), np.zeros(r - nb)])), False)
        conditions[f"mpc_{c}"] = ((lambda t: lambda idx: KoopmanMPC(model, t["F"].to(dev), t["offset"].to(dev),
                                                                   args.budget, r))(t), True)

    todo = [n for n in conditions if not (run_dir / f"{n}.pt").exists()]
    if todo:
        src = resolve_sources(cfg.data.z_dir)
        logger.info("Loading the LLM and the RET encoder ...")
        llm, layer, tok, pad_id, in_dev, encoder = load_llm_and_encoder(src["checkpoint"], src["ret_config"], dev)
        V = dirs["V"].to(dev)
        prompts = make_prefixes(src["data_dir"], "test", tok, args.n_prompts, skip=0, max_offset=args.max_offset,
                                max_length=args.max_prefix, seed=args.seed)
        prompts.sort(key=lambda it: len(it["ids"]))
        for i, name in enumerate(todo):
            make, needs_z = conditions[name]
            t0, docs = time.time(), []
            for b in batched(range(len(prompts)), args.batch_size):
                docs += with_backoff(lambda idx: steered_generate(
                    llm, layer, [prompts[j]["ids"] for j in idx], V, make(idx), max_new=args.max_new,
                    temperature=args.temperature, pad_id=pad_id, device=in_dev, seed=args.seed + idx[0],
                    encoder=encoder if needs_z else None), b)
            for b in batched(docs, args.encode_batch_size):
                for d, e in zip(b, with_backoff(lambda x: encode_steered_docs(llm, layer, encoder, x, V, pad_id=pad_id,
                                                                              device=in_dev), b, min_size=1)):
                    d.update(e)
            texts = [tok.decode(d["ids"][d["prefix_length"]:]) for d in docs[:: max(1, len(docs) // 4)][:4]]
            tmp = run_dir / f"{name}.tmp"
            torch.save({"docs": per_doc_sums(model, assigner, docs, args.burn_in, dev), "texts": texts}, tmp)
            tmp.replace(run_dir / f"{name}.pt")
            logger.info("%d/%d %s: %.0fs", i + 1, len(todo), name, time.time() - t0)

    # --- results ---
    runs = {n: torch.load(run_dir / f"{n}.pt", map_location="cpu", weights_only=False) for n in conditions}
    base = pooled_mean(runs["none"]["docs"])
    rows = []
    for t in targets:
        c, target = t["cluster"], t["target"].numpy()
        row = {k: t[k] for k in ("cluster", "occupancy", "pred_mpc", "pred_vector")}
        for cond, name in (("none", "none"), ("random", "random"), ("vector", f"vector_{c}"), ("mpc", f"mpc_{c}")):
            if name in runs:
                row[cond] = target_metrics(runs[name]["docs"], target, base, c)
        rows.append(row)

    def cost(names):
        ds = [d for n in names for d in runs[n]["docs"]]
        return {"edit": float(np.mean([d["u"] for d in ds])),
                "nll": float(sum(d["nll"] for d in ds) / max(sum(d["n"] for d in ds), 1)),
                "tokens": float(np.mean([d["n"] for d in ds]))}

    groups = {"none": ["none"], "random": ["random"] if "random" in runs else [],
              "vector": [f"vector_{t['cluster']}" for t in targets], "mpc": [f"mpc_{t['cluster']}" for t in targets]}
    summary = {}
    for g, names in groups.items():
        if names:
            summary[g] = {"progress": float(np.mean([x[g]["progress"][0] for x in rows])),
                          "occupancy": float(np.mean([x[g]["occupancy"][0] for x in rows])), **cost(names)}
    rank = {k: spearman([x[f"pred_{k}"] for x in rows], [x[k]["progress"][0] for x in rows]) for k in ("mpc", "vector")}
    wins = sum(x["mpc"]["progress"][0] > x["vector"]["progress"][0] for x in rows)
    out = {"model": ctrl["model_path"], "budget": args.budget, "run_dir": str(run_dir), "targets": rows,
           "summary": summary, "spearman_predicted_vs_measured": rank, "mpc_beats_vector": wins, "settings": settings}
    with open(cdir / "closed_loop.json", "w") as f:
        json.dump(json_clean(out), f, indent=2)

    label = {"none": "no edit", "random": "random direction", "vector": "constant steering vector",
             "mpc": "Koopman feedback control"}
    lines = ["# Steering z to a target cluster", "",
             f"{args.n_prompts} prompts, {args.max_new} tokens each, edit size at most {args.budget:g}·‖h‖. Progress is the "
             "position of the average z of the generated text on the line from unsteered text (0) to the target cluster "
             "(1). z never contains the edit itself.", "", "## Average over targets", "",
             "| condition | progress | time in target cluster | mean edit size | NLL (unsteered model) | scored tokens |",
             "|---|---|---|---|---|---|"]
    lines += [f"| {label[g]} | {s['progress']:.3f} | {100 * s['occupancy']:.1f}% | {s['edit']:.2f} | {s['nll']:.2f} | "
              f"{s['tokens']:.0f} |" for g, s in summary.items()]
    lines += ["", f"- Feedback control gets closer than the constant vector on {wins} of {len(rows)} targets.",
              f"- Rank correlation between predicted and measured progress across targets: {rank['mpc']:.2f} (feedback), "
              f"{rank['vector']:.2f} (constant vector).", "", "## Per target", "",
              "| cluster | natural share | predicted, feedback | measured, feedback | predicted, vector | measured, vector "
              "| time in target: no edit / vector / feedback |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {x['cluster']} | {100 * x['occupancy']:.1f}% | {x['pred_mpc']:.2f} | {fmt(x['mpc']['progress'])} | "
              f"{x['pred_vector']:.2f} | {fmt(x['vector']['progress'])} | {100 * x['none']['occupancy'][0]:.1f}% / "
              f"{100 * x['vector']['occupancy'][0]:.1f}% / {100 * x['mpc']['occupancy'][0]:.1f}% |" for x in rows]
    text = "\n".join(lines) + "\n"
    (cdir / "closed_loop.md").write_text(text)
    samples = ["# Samples (the same prompts in every condition)", ""]
    for n, run in runs.items():
        samples += [f"## {n}", ""] + [f"```\n{x[:600]}\n```\n" for x in run["texts"]]
    (cdir / "closed_loop_samples.md").write_text("\n".join(samples))
    print("\n" + text)
    plot_progress(rows, cdir / "closed_loop.png")
    logger.info("Wrote %s", cdir / "closed_loop.md")


if __name__ == "__main__":
    main()
