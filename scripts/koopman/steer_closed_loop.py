#!/usr/bin/env python3
"""Steer z to chosen behaviour clusters and measure how far the text moves (KOOPMAN.md, section 6, step 3).

The same prompts are continued with every method, one target cluster at a time:

    none     no edit
    ret      RET's own steering: at every token, follow the encoder's gradient toward the target cluster
    vector   the usual steering vector: mean h of the target cluster minus the overall mean h, held constant
    random   a random direction per prompt (one of the random control directions' span)
    mpc      feedback control: at every token, read z_t, plan T tokens ahead with K and B, apply the first input

``--budget`` is the largest edit as a fraction of ||h||. Success is measured on the clean z of the generated
text, which never contains the edit itself; the z of the edited hidden states is reported next to it.
Needs control.pt from fit_control.py. Writes closed_loop*_b<budget>.* to <experiment_dir>/control/, updated
after every method. Finished runs are kept, so the job can be resubmitted.

    python scripts/koopman/steer_closed_loop.py configs/koopman/gptoss20b.yaml --budget 0.5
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
from fit_control import BLUE, GRID, INK, MUTED, ORANGE, fmt, json_clean, style  # noqa: E402

from koopman.config import add_config_args, load_koopman_config  # noqa: E402
from koopman.control import (KoopmanMPC, MPCPlanner, average_progress, interval, linear_parts, load_assigner,  # noqa: E402
                             natural_stats, per_doc_sums, pooled_mean, simulate_push, spearman, target_metrics,
                             tune_gain)
from koopman.data import open_split  # noqa: E402
from koopman.forecasters import load_forecaster  # noqa: E402
from koopman.steering import (GradientSteering, OpenLoop, encode_steered_docs, load_llm_and_encoder,  # noqa: E402
                              make_prefixes, resolve_sources, steered_generate, with_backoff)

logger = logging.getLogger("steer_closed_loop")

AQUA = "#00b894"
LABEL = {"none": "no edit", "random": "random direction", "vector": "constant steering vector",
         "mpc": "Koopman feedback control", "ret": "RET gradient steering"}
COLOR = {"mpc": BLUE, "vector": ORANGE, "ret": AQUA}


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


def plot_methods(rows: list[dict], summary: dict, path: Path) -> None:
    """Measured progress of every method, per target and on average."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    methods = [m for m in COLOR if m in summary]
    names = ["average"] + [f"cluster {r['cluster']}" for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 1.6 + 0.5 * len(names)), constrained_layout=True)
    style(ax)
    ax.grid(False, axis="y")
    ax.grid(axis="x", color=GRID, lw=0.8)
    y = np.arange(len(names), dtype=float)
    y[1:] += 0.4  # a gap below the average
    for i, m in enumerate(methods):
        v = np.array([summary[m]["progress"]] + [r[m]["progress"] for r in rows], dtype=float)
        ax.errorbar(v[:, 0], y + 0.24 * (i - (len(methods) - 1) / 2), xerr=np.abs(v[:, 1:].T - v[:, 0]), fmt="o", ms=8,
                    color=COLOR[m], mec="white", mew=1.5, elinewidth=1.5, label=LABEL[m])
    ax.axvline(0, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlabel("progress of the text to the target (0 = unsteered, 1 = at the target)", color=INK)
    ax.set_title("How far does each method move the text?", loc="left", fontsize=11, color=INK)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncols=len(methods), frameon=False, fontsize=9,
               labelcolor=INK)
    fig.savefig(path, dpi=170)
    plt.close(fig)


def report(cdir: Path, run_dir: Path, targets: list[dict], groups: dict[str, list[str]], ctrl: dict, args,
           settings: dict) -> str:
    """Tables and figures for the methods in ``groups`` (method -> its run for every target)."""
    runs = {n: torch.load(run_dir / f"{n}.pt", map_location="cpu", weights_only=False)
            for names in groups.values() for n in dict.fromkeys(names)}
    docs = {n: r["docs"] for n, r in runs.items()}
    base = pooled_mean(docs["none"])
    goals = [t["target"].numpy() for t in targets]
    rows = []
    for i, t in enumerate(targets):
        row = {k: t[k] for k in ("cluster", "occupancy", "pred_mpc", "pred_vector")}
        row.update({m: target_metrics(docs[names[i]], goals[i], base, t["cluster"]) for m, names in groups.items()})
        rows.append(row)

    summary, boot = {}, {}
    for m, names in groups.items():
        ds = [d for n in dict.fromkeys(names) for d in docs[n]]
        boot[m] = average_progress([docs[n] for n in names], goals, docs["none"])
        summary[m] = {"progress": interval(boot[m]),
                      "progress_seen": interval(average_progress([docs[n] for n in names], goals, docs["none"],
                                                                 key="s_sum_seen")),
                      "occupancy": float(np.mean([x[m]["occupancy"][0] for x in rows])),
                      "edit": float(np.mean([d["u"] for d in ds])),
                      "nll": float(sum(d["nll"] for d in ds) / max(sum(d["n"] for d in ds), 1)),
                      "tokens": float(np.mean([d["n"] for d in ds]))}
    pairs = [(a, b) for a, b in (("ret", "vector"), ("ret", "mpc"), ("mpc", "vector")) if a in groups and b in groups]
    compare = {f"{a}_minus_{b}": {"difference": interval(boot[a] - boot[b]),
                                  "wins": sum(x[a]["progress"][0] > x[b]["progress"][0] for x in rows)} for a, b in pairs}
    rank = {m: spearman([x[f"pred_{m}"] for x in rows], [x[m]["progress"][0] for x in rows])
            for m in ("mpc", "vector") if m in groups}
    stem = f"b{args.budget:g}"
    with open(cdir / f"closed_loop_{stem}.json", "w") as f:
        json.dump(json_clean({"model": ctrl["model_path"], "budget": args.budget, "gradient_steps": args.gradient_steps,
                              "run_dir": str(run_dir), "targets": rows, "summary": summary, "compare": compare,
                              "spearman_predicted_vs_measured": rank, "settings": settings}), f, indent=2)

    order = [m for m in LABEL if m in groups]
    steered = [m for m in ("vector", "mpc", "ret") if m in groups]
    lines = ["# Steering z to a target cluster", "",
             f"{args.n_prompts} prompts, {args.max_new} tokens each, edit size at most {args.budget:g}·‖h‖. Progress is the "
             "position of the average z on the line from unsteered text (0) to the target cluster (1). Brackets are 95% "
             "intervals over prompts.", "",
             "- **Progress of the text**: z of the generated text alone. This is the result: it only moves if the model "
             "writes something else.",
             "- **Progress of the edited h**: z of the hidden states with the edits added. The gradient pushes this number "
             "directly, so on its own it says nothing about behaviour.", "",
             "## Average over targets", "",
             "| method | progress of the text | progress of the edited h | time in target cluster | mean edit size | "
             "NLL (unsteered model) | scored tokens |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {LABEL[m]} | {fmt(s['progress'], 3)} | {fmt(s['progress_seen'], 3)} | {100 * s['occupancy']:.1f}% | "
              f"{s['edit']:.2f} | {s['nll']:.2f} | {s['tokens']:.0f} |" for m, s in ((m, summary[m]) for m in order)]
    lines += [""] + [f"- {LABEL[a]} minus {LABEL[b]}: {fmt(c['difference'], 3)}, ahead on {c['wins']} of {len(rows)} targets."
                     for (a, b), c in zip(pairs, compare.values())]
    lines += [f"- Rank correlation between predicted and measured progress across targets, {LABEL[m]}: {r:.2f}."
              for m, r in rank.items()]
    if steered:
        head = (["cluster", "natural share"] + [f"predicted, {LABEL[m]}" for m in rank] + [LABEL[m] for m in steered]
                + ["time in target: " + " / ".join(LABEL[m] for m in ["none"] + steered)])
        lines += ["", "## Per target (progress of the text)", "", "| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
        lines += ["| " + " | ".join([str(x["cluster"]), f"{100 * x['occupancy']:.1f}%"]
                                    + [f"{x[f'pred_{m}']:.2f}" for m in rank] + [fmt(x[m]["progress"]) for m in steered]
                                    + [" / ".join(f"{100 * x[m]['occupancy'][0]:.1f}%" for m in ["none"] + steered)]) + " |"
                  for x in rows]
        plot_methods(rows, summary, cdir / f"closed_loop_methods_{stem}.png")
    if len(rank) == 2:
        plot_progress(rows, cdir / f"closed_loop_{stem}.png")
    text = "\n".join(lines) + "\n"
    (cdir / f"closed_loop_{stem}.md").write_text(text)
    samples = ["# Samples (the same prompts in every run)", ""]
    for n, run in runs.items():
        samples += [f"## {n}", ""] + [f"```\n{x[:600]}\n```\n" for x in run["texts"]]
    (cdir / f"closed_loop_samples_{stem}.md").write_text("\n".join(samples))
    return text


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
    p.add_argument("--gradient-steps", type=int, default=3, help="RET steering: small gradient steps per token")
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
    if args.gradient_steps < 1:
        raise SystemExit("--gradient-steps must be at least 1")
    cfg = load_koopman_config(args.config, args.overrides)
    cdir = Path(args.control_dir) if args.control_dir else Path(cfg.experiment_dir) / "control"
    dev = args.device
    ctrl = torch.load(cdir / "control.pt", map_location="cpu", weights_only=False)
    dirs = torch.load(cdir / "directions.pt", map_location="cpu", weights_only=False)
    args.budget = float(ctrl["budget"] if args.budget is None else args.budget)
    model, _ = load_forecaster(ctrl["model_path"], dev)
    assigner = load_assigner(cfg, model.d, dev)

    # runs are only reused if B and every setting that affects them are unchanged (the gradient steps only affect
    # the ret runs and are part of their names)
    settings = {k: v for k, v in vars(args).items()
                if k not in ("config", "control_dir", "device", "encode_batch_size", "gradient_steps")}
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

    V, scale = dirs["V"].to(dev), torch.tensor(dirs["scale"], dtype=torch.float32, device=dev)
    # name -> (controller for a batch of prompts, V, does it read the encoder)
    conditions = {"none": (constant(np.zeros(r)), V, False)}
    groups = {"none": ["none"] * len(targets), "ret": [], "vector": []}  # in the order they are run
    for t in targets:
        c = t["cluster"]
        name = f"ret_{c}_gs{args.gradient_steps}"
        conditions[name] = ((lambda c: lambda idx: GradientSteering(assigner, c, args.budget, args.gradient_steps,
                                                                    float(scale)))(c), scale, True)
        groups["ret"].append(name)
        conditions[f"vector_{c}"] = (constant(np.concatenate([t["vector"].numpy(), np.zeros(r - nb)])), V, False)
        groups["vector"].append(f"vector_{c}")
    if dirs["n_random"]:
        v = np.zeros((args.n_prompts, r))
        v[:, nb:] = np.random.default_rng(args.seed).normal(size=(args.n_prompts, dirs["n_random"]))
        conditions["random"] = (constant(args.budget * v / np.linalg.norm(v, axis=1, keepdims=True)), V, False)
        groups["random"] = ["random"] * len(targets)
    groups["mpc"] = [f"mpc_{t['cluster']}" for t in targets]
    for t in targets:
        conditions[f"mpc_{t['cluster']}"] = ((lambda t: lambda idx: KoopmanMPC(
            model, t["F"].to(dev), t["offset"].to(dev), args.budget, r))(t), V, True)

    n_todo, n_done, llm = sum(not (run_dir / f"{n}.pt").exists() for n in conditions), 0, None
    finished: dict[str, list[str]] = {}
    for group, names in groups.items():
        for name in dict.fromkeys(names):
            if (run_dir / f"{name}.pt").exists():
                continue
            if llm is None:
                src = resolve_sources(cfg.data.z_dir)
                logger.info("Loading the LLM and the RET encoder ...")
                llm, layer, tok, pad_id, in_dev, encoder = load_llm_and_encoder(src["checkpoint"], src["ret_config"], dev)
                prompts = make_prefixes(src["data_dir"], "test", tok, args.n_prompts, skip=0, max_offset=args.max_offset,
                                        max_length=args.max_prefix, seed=args.seed)
                prompts.sort(key=lambda it: len(it["ids"]))
            make, Vc, reads_encoder = conditions[name]
            t0, docs = time.time(), []
            for b in batched(range(len(prompts)), args.batch_size):
                docs += with_backoff(lambda idx: steered_generate(
                    llm, layer, [prompts[j]["ids"] for j in idx], Vc, make(idx), max_new=args.max_new,
                    temperature=args.temperature, pad_id=pad_id, device=in_dev, seed=args.seed + idx[0],
                    encoder=encoder if reads_encoder else None), b)
            for b in batched(docs, args.encode_batch_size):
                for d, e in zip(b, with_backoff(lambda x: encode_steered_docs(llm, layer, encoder, x, Vc, pad_id=pad_id,
                                                                              device=in_dev), b, min_size=1)):
                    d.update(e)
            texts = [tok.decode(d["ids"][d["prefix_length"]:]) for d in docs[:: max(1, len(docs) // 4)][:4]]
            tmp = run_dir / f"{name}.tmp"
            torch.save({"docs": per_doc_sums(model, assigner, docs, args.burn_in, dev), "texts": texts}, tmp)
            tmp.replace(run_dir / f"{name}.pt")
            n_done += 1
            logger.info("%d/%d %s: %.0fs", n_done, n_todo, name, time.time() - t0)
        finished[group] = names
        text = report(cdir, run_dir, targets, finished, ctrl, args, settings)  # a timeout keeps what is done
        logger.info("Report updated with: %s", ", ".join(finished))
    print("\n" + text)
    logger.info("Wrote %s", cdir / f"closed_loop_b{args.budget:g}.md")


if __name__ == "__main__":
    main()
