#!/usr/bin/env python3
"""Build the out-of-distribution test sets for the Koopman OOD ladder (KOOPMAN.md, section 5).

Each set is saved as Arrow splits <out-dir>/<set>/{val,test}: val (200 docs) is only used to refit K,
test (1000 docs) is evaluated. The layout matches data/numina_math_64k_samples/GptOss20B
(text = the full formatted chat with special tokens, prompt_length = prompt tokens), so
export_z.py reads it with ``--data-override data.local_dir=<out-dir>/<set>``.

    level 1  numina_high   the level-0 NuminaMath test problems, GPT-OSS at reasoning_effort=high
             numina_t1     the same problems at temperature 1.0
    level 2  mmlu          MMLU questions (57 subjects), GPT-OSS's own answers
    level 3  numina_ref    the same problems with the dataset's reference solution as the assistant turn
                           (text not written by GPT-OSS, no analysis channel)
    level 4  tinystories   TinyStories validation stories as raw text (export with data.scaffolding=chatify)

numina_high, numina_t1 and mmlu are generated with vLLM (GPU, run it in the vllm environment);
numina_ref and tinystories only need the tokenizer.

    python scripts/koopman/prepare_ood.py --sets numina_high numina_t1 mmlu numina_ref tinystories
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import logging
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
logger = logging.getLogger("prepare_ood")

GEN_SETS = {
    "numina_high": {"source": "numina", "reasoning_effort": "high", "temperature": 0.6},
    "numina_t1": {"source": "numina", "reasoning_effort": "medium", "temperature": 1.0},
    "mmlu": {"source": "mmlu", "reasoning_effort": "medium", "temperature": 0.6},
}
ALL_SETS = [*GEN_SETS, "numina_ref", "tinystories"]
SPLITS = ("val", "test")


def _stratified_subsample():
    """The level-0 subsampler, so numina_* sets use exactly the level-0 test problems."""
    path = ROOT / "scripts" / "data_preparation_scripts" / "generate_numina_completions.py"
    spec = importlib.util.spec_from_file_location("generate_numina_completions", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.stratified_subsample


# ---------------------------------------------------------------------------
# Prompt sources: lists of {"user": str, "source": str, ...} per split
# ---------------------------------------------------------------------------

def numina_items(numina_dir: Path, n: dict[str, int], seed: int) -> dict[str, list[dict]]:
    from datasets import load_from_disk
    subsample = _stratified_subsample()
    out = {}
    for split in SPLITS:
        ds = load_from_disk(str(numina_dir / split))
        idx = subsample(ds["source"], n[split], seed=seed)
        items = []
        for i in idx:
            row = ds[i]
            sol = row.get("solution")
            if sol is None and isinstance(row.get("text"), str) and "\n\nSolution: " in row["text"]:
                sol = row["text"].split("\n\nSolution: ", 1)[1]
            items.append({"index": int(i), "source": row["source"], "problem": row["problem"], "solution": sol,
                          "user": f"Problem: {row['problem']}\n\nSolution:"})
        out[split] = items
        logger.info("numina %s: %d problems (stratified, seed %d)", split, len(items), seed)
    return out


def mmlu_items(n: dict[str, int], seed: int) -> dict[str, list[dict]]:
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split="test")
    perm = np.random.default_rng(seed).permutation(len(ds))
    picks = {"test": perm[: n["test"]], "val": perm[n["test"]: n["test"] + n["val"]]}
    out = {}
    for split in SPLITS:
        items = []
        for i in picks[split]:
            row = ds[int(i)]
            options = "\n".join(f"{'ABCD'[j]}. {c}" for j, c in enumerate(row["choices"]))
            user = f"{row['question']}\n\n{options}\n\nAnswer with the letter of the correct option."
            items.append({"index": int(i), "source": row["subject"], "problem": row["question"], "user": user})
        out[split] = items
        logger.info("mmlu %s: %d questions", split, len(items))
    return out


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

def chat_prompt(tokenizer, system: str, user: str, effort: str) -> str:
    return tokenizer.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                         tokenize=False, add_generation_prompt=True, reasoning_effort=effort)


def generate_rows(llm, tokenizer, items: list[dict], *, system: str, effort: str, temperature: float,
                  max_new_tokens: int, seed: int) -> dict[str, list]:
    from vllm import SamplingParams
    prompts = [chat_prompt(tokenizer, system, it["user"], effort) for it in items]
    outs = llm.generate(prompts, SamplingParams(temperature=temperature, max_tokens=max_new_tokens, seed=seed))
    rows: dict[str, list] = {k: [] for k in ("text", "prompt_length", "source", "problem", "generation_raw",
                                             "finish_reason")}
    for it, o in zip(items, outs):
        p, g = list(o.prompt_token_ids), list(o.outputs[0].token_ids)
        # decode(skip_special_tokens=False) round-trips to the exact token ids the model saw
        rows["text"].append(tokenizer.decode(p + g, skip_special_tokens=False))
        rows["prompt_length"].append(len(p))
        rows["source"].append(it["source"])
        rows["problem"].append(it["problem"])
        rows["generation_raw"].append(tokenizer.decode(g, skip_special_tokens=False))
        rows["finish_reason"].append(str(o.outputs[0].finish_reason or ""))
    return rows


def reference_rows(tokenizer, items: list[dict], *, system: str, effort: str) -> dict[str, list]:
    rows: dict[str, list] = {k: [] for k in ("text", "prompt_length", "source", "problem", "generation_raw")}
    skipped = 0
    for it in items:
        if not it.get("solution"):
            skipped += 1
            continue
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": it["user"]}]
        prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                               reasoning_effort=effort)
        full = tokenizer.apply_chat_template(msgs + [{"role": "assistant", "content": it["solution"]}],
                                             tokenize=False, add_generation_prompt=False, reasoning_effort=effort)
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        f_ids = tokenizer.encode(full, add_special_tokens=False)
        pl = 0
        while pl < min(len(p_ids), len(f_ids)) and p_ids[pl] == f_ids[pl]:
            pl += 1
        rows["text"].append(full)
        rows["prompt_length"].append(pl)
        rows["source"].append(it["source"])
        rows["problem"].append(it["problem"])
        rows["generation_raw"].append(it["solution"])
    if skipped:
        logger.warning("numina_ref: %d problems without a reference solution skipped", skipped)
    return rows


def tinystories_rows(n: dict[str, int], seed: int) -> dict[str, dict[str, list]]:
    from datasets import load_dataset
    ds = load_dataset("roneneldan/TinyStories", split="validation")
    # >= 120 words (~150 tokens) so most stories hold a full 128-step evaluation window
    texts = [t for t in ds["text"] if isinstance(t, str) and len(t.split()) >= 120]
    perm = np.random.default_rng(seed).permutation(len(texts))
    picks = {"test": perm[: n["test"]], "val": perm[n["test"]: n["test"] + n["val"]]}
    return {split: {"text": [texts[int(i)] for i in picks[split]], "source": ["tinystories"] * len(picks[split])}
            for split in SPLITS}


def save_set(out_dir: Path, name: str, rows_by_split: dict[str, dict[str, list]], info: dict) -> None:
    from datasets import Dataset
    summary = {"set": name, **info, "splits": {}}
    for split, rows in rows_by_split.items():
        ds = Dataset.from_dict(rows)
        path = out_dir / name / split
        path.mkdir(parents=True, exist_ok=True)
        ds.save_to_disk(str(path))
        chars = [len(t) for t in rows.get("generation_raw", rows["text"])]
        s = {"num_docs": len(ds), "mean_chars": float(np.mean(chars)) if chars else 0.0,
             "sources": dict(Counter(rows["source"]).most_common(12))}
        if "finish_reason" in rows:
            s["truncated_fraction"] = float(np.mean([r == "length" for r in rows["finish_reason"]]))
        if "prompt_length" in rows:
            s["mean_prompt_length"] = float(np.mean(rows["prompt_length"]))
        summary["splits"][split] = s
        logger.info("%s/%s: %d docs -> %s", name, split, len(ds), path)
    with open(out_dir / name / "info.json", "w") as f:
        json.dump(summary, f, indent=2)


def done(out_dir: Path, name: str) -> bool:
    return all((out_dir / name / s / "dataset_info.json").exists() for s in SPLITS)


def main(argv=None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sets", nargs="+", default=ALL_SETS, choices=ALL_SETS)
    p.add_argument("--out-dir", default="data/ood")
    p.add_argument("--numina-dir", default="data/numina_math", help="output of prepare_numina_splits.py")
    p.add_argument("--model", default="openai/gpt-oss-20b")
    p.add_argument("--n-val", type=int, default=200)
    p.add_argument("--n-test", type=int, default=1000)
    p.add_argument("--max-new-tokens", type=int, default=2048, help="same as level 0")
    p.add_argument("--seed", type=int, default=42, help="42 = the level-0 NuminaMath test problems")
    p.add_argument("--system-message", default="You are a helpful assistant.")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)

    out_dir = Path(args.out_dir)
    n = {"val": args.n_val, "test": args.n_test}
    todo = [s for s in args.sets if args.overwrite or not done(out_dir, s)]
    for s in set(args.sets) - set(todo):
        logger.info("%s already built under %s (use --overwrite to redo)", s, out_dir / s)
    if not todo:
        return

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    numina = None
    if any(s in todo for s in ("numina_high", "numina_t1", "numina_ref")):
        numina = numina_items(Path(args.numina_dir), n, args.seed)

    gen_todo = [s for s in todo if s in GEN_SETS]
    if gen_todo:
        from vllm import LLM
        llm = LLM(model=args.model, tensor_parallel_size=1, trust_remote_code=True, seed=args.seed)
        for name in gen_todo:
            spec = GEN_SETS[name]
            items = numina if spec["source"] == "numina" else mmlu_items(n, args.seed)
            rows = {split: generate_rows(llm, tokenizer, items[split], system=args.system_message,
                                         effort=spec["reasoning_effort"], temperature=spec["temperature"],
                                         max_new_tokens=args.max_new_tokens, seed=args.seed)
                    for split in SPLITS}
            save_set(out_dir, name, rows, {"model": args.model, "max_new_tokens": args.max_new_tokens,
                                           "seed": args.seed, "system_message": args.system_message, **spec})

    if "numina_ref" in todo:
        rows = {split: reference_rows(tokenizer, numina[split], system=args.system_message, effort="medium")
                for split in SPLITS}
        save_set(out_dir, "numina_ref", rows, {"source": "numina reference solutions", "seed": args.seed,
                                               "system_message": args.system_message})

    if "tinystories" in todo:
        save_set(out_dir, "tinystories", tinystories_rows(n, args.seed),
                 {"source": "roneneldan/TinyStories validation", "seed": args.seed,
                  "export_note": "export with --data-override data.scaffolding=chatify"})
    print(f"Done. OOD sets under {out_dir}: {', '.join(args.sets)}")


if __name__ == "__main__":
    main()
