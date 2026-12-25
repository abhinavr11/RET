#!/usr/bin/env python3
"""Steer the LLM with random inputs and record how z responds (KOOPMAN.md, section 6, step 1).

At every generated token t the layer-L hidden state is edited, h_t -> h_t + V u_t, with u_t a random
piecewise-constant signal that does not depend on the text. Writes under <experiment_dir>/control/:

    directions.pt            V and what each column is (behaviour directions, then random ones)
    shards/<split>_NNNN.npz  generated tokens and inputs (a resubmitted job continues from here)
    z/<split>/               a normal z split (clean z of the generated text) plus, per token:
        u.npy                input applied while the model read the token
        z_seen.npy           z if the encoder also sees the edits
        nll.npy              negative log-likelihood of the token under the *unsteered* model

``fit`` uses prompts of the val split, ``eval`` prompts of the test split.

    python scripts/koopman/steer_excite.py configs/koopman/gptoss20b.yaml
"""
from __future__ import annotations

import argparse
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

from export_z import SplitWriter, batched  # noqa: E402

from koopman.config import add_config_args, load_koopman_config  # noqa: E402
from koopman.control import load_assigner  # noqa: E402
from koopman.data import ZSplit  # noqa: E402
from koopman.steering import (OpenLoop, behaviour_directions, encode_steered_docs, excitation, layer_states,  # noqa: E402
                              load_docs, load_llm_and_encoder, make_prefixes, resolve_sources, save_docs,
                              steered_generate, with_backoff)

logger = logging.getLogger("steer_excite")


def compute_directions(cfg, llm, args, device) -> dict:
    """Mean h per behaviour cluster on unsteered val documents (generated tokens only) -> V."""
    model, layer, _tok, pad_id, in_dev, _enc = llm
    zs = ZSplit(Path(cfg.data.z_dir) / cfg.data.val_split, max_docs=args.direction_docs)
    ids_all = np.memmap(zs.dir / "input_ids.bin", dtype=np.int32, mode="r")
    with open(zs.dir / "meta.json") as f:
        if int(json.load(f)["total_tokens"]) != len(ids_all):
            raise ValueError(f"{zs.dir}: input_ids.bin does not match meta.json")
    if not zs.prompt_lengths.any():
        raise SystemExit(f"{zs.dir} has no prompt lengths; re-export it with a prompt_length column")
    assigner = load_assigner(cfg, zs.d, device)
    h_sum = counts = None
    norms = []
    for batch in batched(range(zs.num_docs), args.encode_batch_size):
        def run(docs):
            nonlocal h_sum, counts
            seqs = [np.asarray(ids_all[zs.offsets[i]: zs.offsets[i] + zs.lengths[i]]) for i in docs]
            h, _, _ = layer_states(model, layer, seqs, pad_id, in_dev)
            for b, i in enumerate(docs):
                P, L = int(zs.prompt_lengths[i]), int(zs.lengths[i])
                if L <= P:
                    continue
                x = h[b, P:L].to(device)
                n = x.norm(dim=1)
                keep = n < 5 * n.median()  # attention-sink tokens have huge norms
                c = assigner.assign(zs.doc(i)[P:].to(device))[keep]
                if h_sum is None:
                    h_sum = torch.zeros(assigner.K, x.shape[1], dtype=torch.float64, device=device)
                    counts = torch.zeros(assigner.K, dtype=torch.float64, device=device)
                h_sum.index_add_(0, c, x[keep].double())
                counts.index_add_(0, c, torch.ones(len(c), dtype=torch.float64, device=device))
                norms.append(n[keep].cpu())
            return list(docs)
        with_backoff(run, batch, min_size=1)
    scale = float(torch.cat(norms).median())
    d = behaviour_directions(h_sum, counts, args.n_dirs, args.n_random, scale, min_count=args.min_cluster_tokens,
                             seed=args.seed)
    logger.info("Directions: %d behaviour (%.0f%% of the between-cluster variance) + %d random; typical ||h|| = %.1f",
                d["n_behaviour"], 100 * d["between_cluster_variance_captured"], d["n_random"], scale)
    return d


def generate_split(name: str, items: list[dict], llm, dirs: dict, args, shard_dir: Path, seed: int, device) -> list[Path]:
    model, layer, _tok, pad_id, in_dev, _enc = llm
    V = dirs["V"].to(device)
    items = sorted(items, key=lambda it: len(it["ids"]))  # little padding inside a batch
    u_all = excitation(len(items), args.max_new, dirs["n_behaviour"], dirs["n_random"], strengths=args.strengths,
                       holds=args.holds, p_off=args.p_off, p_random=args.p_random, rng=np.random.default_rng(seed))
    paths = []
    n_batches = (len(items) + args.batch_size - 1) // args.batch_size
    for s in range(n_batches):
        path = shard_dir / f"{name}_{s:04d}.npz"
        paths.append(path)
        if path.exists():
            continue
        t0 = time.time()
        idx = list(range(s * args.batch_size, min((s + 1) * args.batch_size, len(items))))

        def run(sub):
            docs = steered_generate(model, layer, [items[i]["ids"] for i in sub], V, OpenLoop(u_all[sub]),
                                    max_new=args.max_new, temperature=args.temperature, pad_id=pad_id, device=in_dev,
                                    seed=seed + 1000 * s + sub[0])
            for d, i in zip(docs, sub):
                d["doc_index"] = items[i]["doc_index"]
            return docs

        docs = with_backoff(run, idx)
        save_docs(path, docs)
        n_tok = sum(len(d["ids"]) - d["prefix_length"] for d in docs)
        dt = time.time() - t0
        logger.info("%s batch %d/%d: %d tokens in %.0fs (%.0f tok/s)", name, s + 1, n_batches, n_tok, dt, n_tok / dt)
    return paths


def export_split(name: str, paths: list[Path], llm, dirs: dict, args, out_dir: Path, device) -> None:
    model, layer, _tok, pad_id, in_dev, encoder = llm
    V = dirs["V"].to(device)
    docs = [d for p in paths for d in load_docs(p)]
    writer, extra = None, {"u": [], "z_seen": [], "nll": []}
    for batch in batched(docs, args.encode_batch_size):
        res = with_backoff(lambda b: encode_steered_docs(model, layer, encoder, b, V, pad_id=pad_id, device=in_dev),
                           batch, min_size=1)
        for d, r in zip(batch, res):
            if writer is None:
                writer = SplitWriter(out_dir / name, r["z"].shape[1], "float32")
            writer.add(r["z"], d["ids"], d["prefix_length"], d["doc_index"])
            extra["u"].append(d["u"])
            extra["z_seen"].append(r["z_seen"].astype(np.float32))
            extra["nll"].append(r["nll"].astype(np.float32))
    for k, v in extra.items():
        np.save(out_dir / name / f"{k}.npy", np.concatenate(v))
    meta = writer.close({"split": name, "source_mode": "steered", "strengths": args.strengths, "holds": args.holds,
                         "p_off": args.p_off, "p_random": args.p_random, "max_new": args.max_new,
                         "temperature": args.temperature})  # meta.json last: it marks a finished split
    logger.info("Split %s: %d docs, %d tokens -> %s", name, meta["num_docs"], meta["total_tokens"], out_dir / name)


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument("--out", default=None, help="default: <experiment_dir>/control")
    p.add_argument("--n-fit", type=int, default=1536, help="steered generations to fit B (val prompts)")
    p.add_argument("--n-eval", type=int, default=512, help="steered generations to test it (test prompts)")
    p.add_argument("--max-new", type=int, default=384)
    p.add_argument("--max-offset", type=int, default=384, help="start up to this many tokens into the original answer")
    p.add_argument("--max-prefix", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=64, help="halved automatically when the GPU runs out of memory")
    p.add_argument("--encode-batch-size", type=int, default=8)
    p.add_argument("--n-dirs", type=int, default=16, help="behaviour directions (between-cluster differences of h)")
    p.add_argument("--n-random", type=int, default=4, help="random control directions")
    p.add_argument("--strengths", type=float, nargs="+", default=[0.1, 0.25, 0.5], help="edit size / typical ||h||")
    p.add_argument("--holds", type=int, nargs="+", default=[1, 4, 16, 64], help="tokens per constant segment")
    p.add_argument("--p-off", type=float, default=0.25)
    p.add_argument("--p-random", type=float, default=0.25)
    p.add_argument("--direction-docs", type=int, default=300)
    p.add_argument("--min-cluster-tokens", type=int, default=200)
    p.add_argument("--temperature", type=float, default=0.6, help="same as level 0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    args = p.parse_args(argv)
    cfg = load_koopman_config(args.config, args.overrides)
    out = Path(args.out) if args.out else Path(cfg.experiment_dir) / "control"
    plan = [("fit", cfg.data.val_split, args.n_fit), ("eval", "test", args.n_eval)]
    todo = [x for x in plan if not (out / "z" / x[0] / "meta.json").exists()]
    if not todo:
        logger.info("Steered splits already exist under %s", out / "z")
        return

    src = resolve_sources(cfg.data.z_dir)
    logger.info("Loading the LLM and the RET encoder (%s) ...", src["checkpoint"])
    llm = load_llm_and_encoder(src["checkpoint"], src["ret_config"], args.device)
    dpath = out / "directions.pt"
    if dpath.exists():
        dirs = torch.load(dpath, map_location="cpu", weights_only=False)
    else:
        dirs = compute_directions(cfg, llm, args, args.device)
        dirs["strengths"] = list(args.strengths)
        out.mkdir(parents=True, exist_ok=True)
        torch.save(dirs, dpath)

    for name, source, n in todo:
        items = make_prefixes(src["data_dir"], source, llm[2], n, skip=0, max_offset=args.max_offset,
                              max_length=args.max_prefix, seed=args.seed)
        paths = generate_split(name, items, llm, dirs, args, out / "shards", args.seed + (0 if name == "fit" else 10 ** 6),
                               args.device)
        export_split(name, paths, llm, dirs, args, out / "z", args.device)
    logger.info("Done: %s", out)


if __name__ == "__main__":
    main()
