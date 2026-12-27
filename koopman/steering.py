"""Steering a frozen LLM at one layer while reading the RET macrostate online.

The control input is an edit of the hidden state at the output of layer L (the RET layer):

    h_t  ->  h_t + V u_t          V (d_h, r): r fixed directions, u_t (r,): the knobs

Layers <= L never see the edit itself. They only see the tokens it causes, so the *clean*
layer-L states of a steered run can be recomputed exactly by running the unsteered LLM over the
generated tokens (``encode_steered_docs``). z computed from them therefore moves only when the
model's behaviour (its tokens) moves, and u_t can first influence z_{t+1}.

* ``Steerer``            forward hook that adds V u_t at the last position of every forward pass;
* ``StreamingEncoder``   the causal RET encoder with a KV cache, for feedback control;
* ``GradientSteering``   RET's own steering rule: at every token, follow the encoder's gradient to a cluster;
* ``steered_generate``   batched, left-padded sampling with a controller in the loop;
* ``excitation``         random piecewise-constant inputs for system identification;
* ``behaviour_directions``  V from between-cluster differences of h, plus random directions.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def _hidden(output):
    return output[0] if isinstance(output, tuple) else output


def edit_of(u: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """The edit of h behind the inputs u: V u, or for a scalar V the edit is u itself, in units of V."""
    return u * V if V.ndim == 0 else u @ V.T


# ---------------------------------------------------------------------------
# RET encoder with a KV cache
# ---------------------------------------------------------------------------

class StreamingEncoder:
    """Feeds h to a RET encoder chunk by chunk; z equals the full-context encoding.

    ``mask`` (B, T0) marks the valid positions of the first chunk (left padding is fine: the
    encoder uses rotary positions, so only relative distances matter). Later chunks are valid.
    ``step`` stores what it is fed; ``peek`` does not, and is differentiable in h.
    """

    def __init__(self, encoder, mask: torch.Tensor):
        from ret.models.encoders import CausalTransformerEncoder, MLPEncoder
        if isinstance(encoder, MLPEncoder):
            self.pointwise = True
        elif isinstance(encoder, CausalTransformerEncoder):
            self.pointwise = False
            self.cache: list = [None] * len(encoder.layers)
        else:
            raise TypeError(f"StreamingEncoder: unsupported encoder {type(encoder).__name__}")
        self.enc = encoder
        self.valid = mask.bool()
        self.pos = 0

    def _attention(self, i: int, attn, x: torch.Tensor, positions: torch.Tensor, allow: torch.Tensor,
                   keep: bool):
        from ret.models.encoders import _apply_rotary_emb
        B, T, C = x.shape
        q, k, v = (t.view(B, T, attn.nhead, attn.head_dim).transpose(1, 2) for t in attn.qkv(x).chunk(3, dim=-1))
        freqs = torch.outer(positions.float(), attn.inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        q, k = _apply_rotary_emb(q, k, emb.cos(), emb.sin())
        if self.cache[i] is not None:
            k = torch.cat([self.cache[i][0], k], dim=2)
            v = torch.cat([self.cache[i][1], v], dim=2)
        if keep:
            self.cache[i] = (k, v)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=allow)
        return attn.out_proj(out.transpose(1, 2).contiguous().view(B, T, C))

    @torch.no_grad()
    def step(self, h: torch.Tensor) -> torch.Tensor:
        """h: (B, T, d_h) for the next T positions -> z (B, T, d_z)."""
        return self._run(h, keep=True)

    def peek(self, h: torch.Tensor) -> torch.Tensor:
        """z if ``h`` came next, without moving on."""
        return self._run(h, keep=False)

    def _run(self, h: torch.Tensor, keep: bool) -> torch.Tensor:
        h = h.float()
        if self.pointwise:
            return self.enc(h)[0]
        B, T, _ = h.shape
        total = self.pos + T
        valid = self.valid.to(h.device)
        if valid.shape[1] < total:
            valid = torch.cat([valid, torch.ones(B, total - valid.shape[1], dtype=torch.bool, device=h.device)], 1)
        if valid.shape != (B, total):
            raise ValueError(f"mask {tuple(valid.shape)} does not match the {total} positions seen so far")
        q_pos = torch.arange(self.pos, total, device=h.device)
        k_pos = torch.arange(total, device=h.device)
        allow = (k_pos[None] <= q_pos[:, None])[None] & valid[:, None, :]
        allow = allow | (k_pos[None] == q_pos[:, None])[None]  # padding rows attend to themselves (no NaN)
        allow = allow[:, None]
        enc = self.enc
        x = enc.input_proj(h) if enc.proj_position == "begin" else h
        for i, layer in enumerate(enc.layers):
            x = x + self._attention(i, layer.attn, layer.norm1(x), q_pos, allow, keep)
            x = x + layer.ff(layer.norm2(x))
        if enc.proj_position != "begin":
            x = enc.output_proj(x)
        if keep:
            self.pos, self.valid = total, valid
        return enc.output_norm(x)


# ---------------------------------------------------------------------------
# Hook and generation
# ---------------------------------------------------------------------------

class OpenLoop:
    """u_t from a precomputed array (B, T, r)."""

    needs_z = False

    def __init__(self, u: np.ndarray | torch.Tensor):
        self.u = torch.as_tensor(u, dtype=torch.float32)

    def __call__(self, n: int, z):
        return self.u[:, n]


class GradientSteering:
    """RET's steering toward one cluster (``evaluation/unsupervised_steering``), for a whole batch at once.

    At every token: find the cluster z_t is in, take the direction d from its center to the target's, and
    move h_t in ``steps`` small steps along the gradient of  z_t . d  with respect to h_t. The steps add up
    to at most ``strength`` * ||h_t||, and there is no edit while z_t is already in the target cluster.
    As in RET, the encoder sees the edited h of all earlier generated tokens.

    Returns the edit in units of ``scale`` (use V = scale), so its norm compares with ||u|| elsewhere.
    """

    needs_h = True

    def __init__(self, assigner, target: int, strength: float, steps: int, scale: float):
        self.assigner, self.target, self.strength, self.steps, self.scale = assigner, target, strength, steps, scale
        self.centers = F.normalize(assigner.centers, dim=-1) if assigner.metric == "cosine" else assigner.centers

    def __call__(self, h: torch.Tensor, stream: StreamingEncoder) -> torch.Tensor:
        """h: (B, d_h), the clean state of the current token."""
        with torch.no_grad():
            current = self.assigner.assign(stream.peek(h[:, None])[:, 0])
        d = self.centers[self.target] - self.centers[current]
        d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-8)  # 0 inside the target cluster
        size = self.strength / self.steps * h.norm(dim=-1, keepdim=True)
        x = h.detach()
        for _ in range(self.steps):
            with torch.enable_grad():
                x = x.detach().requires_grad_(True)
                objective = (self.assigner.transform(stream.peek(x[:, None])[:, 0]) * d).sum()
                grad, = torch.autograd.grad(objective, x)
            norm = grad.norm(dim=-1, keepdim=True)
            x = x.detach() + size * torch.where(norm < 1e-10, torch.zeros_like(grad), grad / norm.clamp_min(1e-10))
        return (x - h) / self.scale


class Steerer:
    """Forward hook on layer L. Call n (0 = the prompt pass) edits the last position, which decides token n."""

    def __init__(self, V: torch.Tensor, controller, stream: StreamingEncoder | None = None):
        self.V = V
        self.controller = controller
        self.stream = stream
        self.n = 0
        self.applied: list[torch.Tensor] = []

    def __call__(self, module, inputs, output):
        h = _hidden(output)
        last = h[:, -1].float()
        needs_h = getattr(self.controller, "needs_h", False)
        if needs_h:  # the stream then holds the edited history
            if h.shape[1] > 1:
                self.stream.step(h[:, :-1])
            u = self.controller(last, self.stream)
        else:
            z = self.stream.step(h)[:, -1] if self.stream is not None else None  # clean z: before the edit
            u = self.controller(self.n, z)
        u = u.to(self.V.device, self.V.dtype)
        edited = last + edit_of(u, self.V).to(h.device)
        if needs_h:
            self.stream.step(edited[:, None])
        self.applied.append(u.detach().cpu())
        self.n += 1
        new = h.clone()
        new[:, -1] = edited.to(h.dtype)
        return (new, *output[1:]) if isinstance(output, tuple) else new


def eos_ids(model) -> list[int]:
    e = getattr(model.generation_config, "eos_token_id", None)
    if e is None:
        return []
    return [int(x) for x in e] if isinstance(e, (list, tuple)) else [int(e)]


@torch.no_grad()
def steered_generate(model, layer, prefixes: list[np.ndarray], V: torch.Tensor, controller, *, max_new: int,
                     temperature: float, pad_id: int, device, seed: int, encoder=None) -> list[dict]:
    """Sample continuations of token-id ``prefixes`` with ``controller`` editing layer L.

    Returns one dict per prefix: ids (P+G,), prefix_length P, u (P+G, r). u[t] is the input applied
    while the model read token t, i.e. it is the u_t of  g(z_{t+1}) = K g(z_t) + B u_t. With a scalar V,
    u is the edit of h itself in units of V (r = d_h).
    """
    B, T = len(prefixes), max(len(p) for p in prefixes)
    ids = torch.full((B, T), int(pad_id), dtype=torch.long)
    mask = torch.zeros(B, T, dtype=torch.long)
    for b, p in enumerate(prefixes):
        ids[b, T - len(p):] = torch.from_numpy(np.asarray(p, dtype=np.int64))
        mask[b, T - len(p):] = 1
    ids, mask = ids.to(device), mask.to(device)
    needs_h = getattr(controller, "needs_h", False)
    if (needs_h or getattr(controller, "needs_z", False)) and encoder is None:
        raise ValueError("this controller needs the RET encoder")
    # a needs_h controller is fed the last prompt position separately, after its edit
    steer = Steerer(V, controller, StreamingEncoder(encoder, mask[:, :-1] if needs_h else mask)
                    if encoder is not None else None)
    sampling = (dict(do_sample=True, temperature=float(temperature), top_k=0, top_p=1.0) if temperature > 0
                else dict(do_sample=False))
    torch.manual_seed(int(seed))
    handle = layer.register_forward_hook(steer)
    try:
        out = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=int(max_new), pad_token_id=int(pad_id),
                             use_cache=True, **sampling)
    finally:
        handle.remove()
    gen = out[:, T:].cpu().numpy()
    applied = torch.stack(steer.applied, 1).numpy()  # (B, forward passes, r)
    if applied.shape[1] != gen.shape[1]:
        raise RuntimeError(f"{applied.shape[1]} forward passes for {gen.shape[1]} tokens: inputs cannot be aligned")
    stop = eos_ids(model)
    docs = []
    for b, p in enumerate(prefixes):
        hit = np.flatnonzero(np.isin(gen[b], stop)) if stop else np.zeros(0, dtype=int)
        G = int(hit[0]) + 1 if len(hit) else gen.shape[1]
        P = len(p)
        u = np.zeros((P + G, applied.shape[2]), dtype=np.float32)
        u[P - 1: P - 1 + G] = applied[b, :G]
        docs.append({"ids": np.concatenate([np.asarray(p, dtype=np.int64), gen[b, :G].astype(np.int64)]),
                     "prefix_length": P, "u": u})
    return docs


def with_backoff(fn, items: list, min_size: int = 2) -> list:
    """fn(items) -> list, halving the batch on CUDA out-of-memory."""
    try:
        return fn(items)
    except torch.cuda.OutOfMemoryError:
        if len(items) <= min_size:
            raise
        logger.warning("CUDA out of memory with batch %d, retrying with %d", len(items), len(items) // 2)
    torch.cuda.empty_cache()  # outside the except block, so the failed batch is no longer referenced
    h = len(items) // 2
    return with_backoff(fn, items[:h], min_size) + with_backoff(fn, items[h:], min_size)


# ---------------------------------------------------------------------------
# Clean re-encoding of (steered) documents
# ---------------------------------------------------------------------------

def _pad_right(seqs: list[np.ndarray], pad_id: int) -> tuple[torch.Tensor, torch.Tensor]:
    T = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), T), int(pad_id), dtype=torch.long)
    mask = torch.zeros(len(seqs), T, dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.from_numpy(np.asarray(s, dtype=np.int64))
        mask[i, : len(s)] = 1
    return ids, mask


@torch.no_grad()
def layer_states(model, layer, seqs: list[np.ndarray], pad_id: int, device, want_nll: bool = False):
    """Unsteered layer output h (B, T, d_h), the mask, and per document the NLL of each token (0 at position 0)."""
    from ret.extraction.hooks import _EarlyExitException
    ids, mask = _pad_right(seqs, pad_id)
    ids, mask = ids.to(device), mask.to(device)
    store = {}

    def hook(_module, _inputs, output):
        store["h"] = _hidden(output).detach()
        if not want_nll:
            raise _EarlyExitException

    handle = layer.register_forward_hook(hook)
    out = None
    try:
        out = model(input_ids=ids, attention_mask=mask, use_cache=False)
    except _EarlyExitException:
        pass
    finally:
        handle.remove()
    nll = None
    if want_nll:
        nll = []
        for b, s in enumerate(seqs):
            L = len(s)
            x = np.zeros(L, dtype=np.float32)
            if L > 1:
                x[1:] = F.cross_entropy(out.logits[b, : L - 1].float(), ids[b, 1:L].to(out.logits.device),
                                        reduction="none").cpu().numpy()
            nll.append(x)
    return store["h"].float(), mask, nll


@torch.no_grad()
def encode_steered_docs(model, layer, encoder, docs: list[dict], V: torch.Tensor, *, pad_id: int, device,
                        want_nll: bool = True) -> list[dict]:
    """z (clean), z_seen (the encoder also sees the edits) and the unsteered NLL for one batch of documents."""
    h, mask, nll = layer_states(model, layer, [d["ids"] for d in docs], pad_id, device, want_nll)
    U = torch.zeros(h.shape[0], h.shape[1], docs[0]["u"].shape[1], device=V.device, dtype=V.dtype)
    for i, d in enumerate(docs):
        U[i, : len(d["ids"])] = torch.from_numpy(d["u"]).to(U)
    h = h.to(V.device)
    m = mask.to(V.device)
    z = encoder(h, attention_mask=m)[0].float().cpu().numpy()
    z_seen = encoder(h + edit_of(U, V), attention_mask=m)[0].float().cpu().numpy()
    return [{"z": z[i, : len(d["ids"])], "z_seen": z_seen[i, : len(d["ids"])],
             "nll": nll[i] if nll is not None else np.zeros(len(d["ids"]), np.float32)} for i, d in enumerate(docs)]


# ---------------------------------------------------------------------------
# Directions and excitation
# ---------------------------------------------------------------------------

@torch.no_grad()
def behaviour_directions(h_sum: torch.Tensor, counts: torch.Tensor, n_dirs: int, n_random: int, scale: float,
                         min_count: int = 50, seed: int = 0) -> dict:
    """Steering directions from per-cluster sums of h.

    The first ``n_dirs`` columns of V span the leading differences between cluster means (the space
    of diff-of-means steering vectors), the last ``n_random`` are random directions orthogonal to
    them, as a control. All have length ``scale``, so ||u|| is the edit size as a fraction of ||h||.
    ``cluster_coeff[c]`` = coordinates of (mean h of cluster c) - (mean h) in the first n_dirs directions.
    """
    h_sum, counts = h_sum.double(), counts.double()
    ok = counts >= min_count
    if int(ok.sum()) < 2:
        raise ValueError(f"only {int(ok.sum())} clusters have >= {min_count} tokens")
    mu = h_sum.sum(0) / counts.sum()
    diff = h_sum / counts.clamp_min(1)[:, None] - mu
    diff[~ok] = 0.0
    p = counts / counts.sum()
    _, S, Vh = torch.linalg.svd(diff * p.sqrt()[:, None], full_matrices=False)
    n_dirs = min(n_dirs, int(ok.sum()) - 1, Vh.shape[0])
    Q = Vh[:n_dirs].T  # (d_h, n_dirs)
    g = torch.Generator().manual_seed(seed)
    R = torch.randn(h_sum.shape[1], n_random, generator=g, dtype=torch.float64).to(Q.device)
    R = R - Q @ (Q.T @ R)
    if n_random:
        R = torch.linalg.qr(R)[0]
    return {
        "V": (torch.cat([Q, R], 1) * scale).float().cpu(),
        "scale": float(scale),
        "n_behaviour": int(n_dirs),
        "n_random": int(n_random),
        "cluster_coeff": (diff @ Q / scale).float().cpu(),
        "cluster_counts": counts.cpu(),
        "between_cluster_variance_captured": float(S[:n_dirs].pow(2).sum() / S.pow(2).sum().clamp_min(1e-300)),
    }


def excitation(n_docs: int, T: int, n_behaviour: int, n_random: int, *, strengths: list[float], holds: list[int],
               p_off: float, p_random: float, rng: np.random.Generator) -> np.ndarray:
    """Random piecewise-constant inputs (n_docs, T, r), symmetric around 0 and independent of the text.

    Each segment lasts a random ``holds`` number of tokens and is off with probability p_off;
    otherwise it is a random direction inside the behaviour or the random group, of a random strength.
    """
    r = n_behaviour + n_random
    u = np.zeros((n_docs, T, r), dtype=np.float32)
    for i in range(n_docs):
        t = 0
        while t < T:
            hold = int(rng.choice(holds))
            if rng.random() >= p_off:
                rand = n_random > 0 and rng.random() < p_random
                lo, hi = (n_behaviour, r) if rand else (0, n_behaviour)
                v = rng.normal(size=hi - lo)
                u[i, t:t + hold, lo:hi] = float(rng.choice(strengths)) * v / max(np.linalg.norm(v), 1e-12)
            t += hold
    return u


# ---------------------------------------------------------------------------
# Loading and storage
# ---------------------------------------------------------------------------

def resolve_sources(z_dir: str | Path) -> dict:
    """RET checkpoint, RET config and the Arrow dataset that ``z_dir`` was exported from."""
    with open(Path(z_dir) / "export_meta.json") as f:
        m = json.load(f)
    # a hidden-state cache has no text: use the Arrow dataset its prompt lengths came from
    data = m.get("prompt_length_source") if m.get("data_mode") == "cached" else m.get("data_source")
    if data in (None, "none") or not Path(data).exists():
        raise SystemExit(f"{z_dir}/export_meta.json: no local Arrow dataset behind this export ({data!r}); steering needs "
                         "its text and prompt_length columns (run from the repo root if the path is relative)")
    return {"checkpoint": m["checkpoint"], "ret_config": m["ret_config"], "data_dir": data}


def load_llm_and_encoder(checkpoint: str | Path, ret_config: str | Path, device: str):
    """(model, layer module, tokenizer, pad id, input device, RET encoder)."""
    from ret.config import load_config
    from ret.extraction.hooks import HiddenStateExtractor
    from ret.utils.checkpointing import load_encoder
    rc = load_config(str(ret_config))
    if not isinstance(rc.llm.layer_index, int):
        raise ValueError(f"steering needs a single-layer RET encoder, got layer_index={rc.llm.layer_index!r}")
    ex = HiddenStateExtractor(rc.llm, device=device)
    ex.cleanup()  # drop its early-exit hook: generation needs the full forward pass
    encoder, _, _ = load_encoder(checkpoint, device=device, config=rc)
    encoder.eval()
    return ex.model, ex._layers[rc.llm.layer_index], ex.tokenizer, int(ex.tokenizer.pad_token_id), ex.input_device, encoder


def make_prefixes(data_dir: str | Path, split: str, tokenizer, n: int, *, skip: int, max_offset: int, max_length: int,
                  seed: int) -> list[dict]:
    """Prompts cut at a random point of the original generation, so steering starts in varied states.

    Documents are a fixed random permutation of the split; ``skip`` jumps over ones used elsewhere.
    """
    from datasets import load_from_disk
    ds = load_from_disk(str(Path(data_dir) / split))
    if "prompt_length" not in ds.column_names:
        raise ValueError(f"{data_dir}/{split} has no prompt_length column")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(ds))
    out: list[dict] = []
    for i in order[skip:]:
        if len(out) == n:
            break
        row = ds[int(i)]
        ids = np.asarray(tokenizer.encode(row["text"], add_special_tokens=False), dtype=np.int64)
        P0 = int(row["prompt_length"])
        off = int(rng.integers(0, max_offset + 1))
        off = min(off, max(len(ids) - P0 - 1, 0))  # never include the original end-of-text token
        if P0 < 1 or P0 + off > max_length or P0 > len(ids):
            continue
        out.append({"ids": ids[: P0 + off], "doc_index": int(i)})
    if len(out) < n:
        logger.warning("%s/%s: only %d of %d prefixes available", data_dir, split, len(out), n)
    return out


def save_docs(path: Path, docs: list[dict]) -> None:
    """One shard of steered documents (written atomically, so a timeout never leaves a partial file)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, ids=np.concatenate([d["ids"] for d in docs]).astype(np.int32),
             lengths=np.array([len(d["ids"]) for d in docs], dtype=np.int64),
             prefix=np.array([d["prefix_length"] for d in docs], dtype=np.int64),
             doc_index=np.array([d.get("doc_index", -1) for d in docs], dtype=np.int64),
             u=np.concatenate([d["u"] for d in docs]).astype(np.float32))
    tmp.replace(path)


def load_docs(path: Path) -> list[dict]:
    with np.load(path) as f:
        ids, lengths, prefix, doc_index, u = f["ids"], f["lengths"], f["prefix"], f["doc_index"], f["u"]
    out, o = [], 0
    for L, P, di in zip(lengths, prefix, doc_index):
        out.append({"ids": ids[o:o + L].astype(np.int64), "prefix_length": int(P), "doc_index": int(di),
                    "u": u[o:o + L]})
        o += int(L)
    return out
