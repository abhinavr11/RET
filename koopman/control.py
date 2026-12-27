"""Koopman control: g(z_{t+1}) = K g(z_t) + B u_t with the lifting g, K and the readout C kept frozen.

* ``SteeredSplit``                   z of steered generations with the inputs u_t;
* ``onestep_moments / solve_onestep``      B by least squares on one-step residuals;
* ``multistep_moments / MultistepFit``     B by least squares on rollouts of length H (still linear in B);
* ``evaluate_control``               does C K^{k-1-j} B u predict what steering does k tokens later?
* ``output_gramian / reach_spectrum``      which directions of z can be reached with a given edit size;
* ``mpc_gain`` / ``KoopmanMPC``      receding-horizon feedback that steers z to a target.

Everything is in standardized z units (std 1 per dimension on the training data). "Null" B's are
refits after flipping the sign of u for random whole documents: the excitation is symmetric, so
this keeps every property of the data except the effect of steering.
"""
from __future__ import annotations

import logging
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from koopman.clusters import ClusterAssigner, build_assigner
from koopman.data import WindowIndex, ZSplit, compute_stats, open_split

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data and model pieces
# ---------------------------------------------------------------------------

class SteeredSplit(ZSplit):
    """A ZSplit of steered generations. prompt_lengths = tokens before steering started."""

    def __init__(self, split_dir: str | Path):
        super().__init__(split_dir, in_memory=True)
        self.u = torch.from_numpy(np.load(self.dir / "u.npy"))
        self.z_seen = torch.from_numpy(np.load(self.dir / "z_seen.npy"))
        self.nll = torch.from_numpy(np.load(self.dir / "nll.npy"))
        if not (len(self.u) == len(self.z_seen) == len(self.nll) == self.z.shape[0]):
            raise ValueError(f"{split_dir}: u / z_seen / nll do not match z")
        self.doc_of = torch.from_numpy(np.repeat(np.arange(self.num_docs), self.lengths))

    def inputs(self, starts, H: int) -> torch.Tensor:
        """u_t ... u_{t+H-1} for every start t: (B, H, r)."""
        s = torch.as_tensor(np.asarray(starts), dtype=torch.long)
        return self.u[s[:, None] + torch.arange(H)[None]]


def linear_parts(model) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(K, C, indices of the non-constant coordinates), float64, for models with z_std = first d coordinates of g."""
    ok = model.kind == "linear_koopman" or (model.kind == "deep_koopman" and model.decoder_kind == "linear_fixed")
    if not ok:
        raise ValueError(f"control needs a linear Koopman model with the linear_fixed readout, got {model.kind}")
    K = model.koopman_matrix().detach().double()
    C = torch.zeros(model.d, model.N, dtype=torch.float64, device=K.device)
    C[:, : model.d] = torch.eye(model.d, dtype=torch.float64, device=K.device)
    return K, C, model.dynamic_index().to(K.device)


@torch.no_grad()
def lift64(model, z: torch.Tensor) -> torch.Tensor:
    return model.lift(model.to_std(z.float())).double()


def load_assigner(cfg, d: int, device) -> ClusterAssigner:
    """The same clusters as eval_horizon.py (k-means fitted on the train split and cached, or RET's)."""
    exp = Path(cfg.experiment_dir)
    cache = exp / "clusters_kmeans.pt"
    if cfg.clusters.source == "none":
        raise ValueError("the control experiment needs clusters (clusters.source=kmeans or ret)")
    if cfg.clusters.source == "kmeans" and cache.exists():
        a = ClusterAssigner.load(cache)
        if a.K == cfg.clusters.K and a.d == d:
            return a.to(device)
        cache = None  # a different clustering is cached: do not overwrite it
    dc = cfg.data
    if cfg.clusters.source == "ret":
        return build_assigner(cfg, open_split(dc.z_dir, dc.val_split, 1, True, "cpu"), torch.zeros(d), torch.ones(d),
                              None, str(device))
    train = open_split(dc.z_dir, dc.train_split, dc.max_train_docs, dc.in_memory, dc.data_device)
    mean, std = compute_stats(train)
    return build_assigner(cfg, train, mean, std, cache, str(device))


# ---------------------------------------------------------------------------
# Fitting B
# ---------------------------------------------------------------------------

@torch.no_grad()
def onestep_moments(model, split: SteeredSplit, *, batch_size: int = 4096, device="cpu") -> dict:
    """Per-document moments of e_{t+1} = g_{t+1} - K g_t against u_t (t = every steered position)."""
    K, _, _ = linear_parts(model)
    r, n_docs = split.u.shape[1], split.num_docs
    starts = WindowIndex(split, 1, True).all_starts()
    A = torch.zeros(r, r, dtype=torch.float64, device=device)
    S = torch.zeros(n_docs, r, model.N, dtype=torch.float64, device=device)
    m = torch.zeros(n_docs, r, dtype=torch.float64, device=device)
    e_sum = torch.zeros(model.N, dtype=torch.float64, device=device)
    for i in range(0, len(starts), batch_size):
        st = starts[i:i + batch_size]
        W = split.gather(st, [0, 1]).to(device)
        U = split.inputs(st, 1)[:, 0].double().to(device)
        E = lift64(model, W[:, 1]) - lift64(model, W[:, 0]) @ K.T
        doc = split.doc_of[torch.as_tensor(st)].to(device)
        A += U.T @ U
        S.index_add_(0, doc, U[:, :, None] * E[:, None, :])
        m.index_add_(0, doc, U)
        e_sum += E.sum(0)
    return {"A": A, "S": S, "m": m, "e_mean": e_sum / max(len(starts), 1), "n": len(starts)}


def solve_onestep(mom: dict, const_index: int | None, *, ridge: float = 1e-3,
                  signs: torch.Tensor | None = None) -> torch.Tensor:
    """B (F, N, r) for each row of ``signs`` (F, docs); signs=None gives the actual fit, F = 1."""
    S, m = mom["S"], mom["m"]
    if signs is None:
        signs = torch.ones(1, S.shape[0])
    signs = signs.to(S)
    r = S.shape[1]
    lam = ridge * float(torch.diagonal(mom["A"]).mean())
    out = []
    for s in signs:
        sm = s @ m
        R = torch.einsum("i,irn->rn", s, S) - sm[:, None] * mom["e_mean"][None]
        A = mom["A"] - sm[:, None] * sm[None] / max(mom["n"], 1)
        out.append(torch.linalg.solve(A + lam * torch.eye(r, dtype=A.dtype, device=A.device), R).T)
    B = torch.stack(out)
    if const_index is not None:
        B[:, const_index] = 0.0
    return B


@torch.no_grad()
def multistep_moments(model, split: SteeredSplit, H: int, *, max_starts: int | None = 400_000, batch_size: int = 1024,
                      device="cpu", seed: int = 0) -> dict:
    """Moments for least squares on  r_k = z_{t+k} - C K^k g_t = sum_{j<k} C K^{k-1-j} B u_{t+j},  k = 1..H.

    Cuu[i, j] = sum_{t,k} u_{t+k-1-i} u_{t+k-1-j}^T,   Cru[doc, i] = sum_{t,k} r_k u_{t+k-1-i}^T.
    """
    K, _, _ = linear_parts(model)
    d, r, n_docs = model.d, split.u.shape[1], split.num_docs
    starts = WindowIndex(split, H, True).all_starts(1, max_starts, seed)
    rel = list(range(H + 1))

    def residuals(st):
        W = split.gather(st, rel).to(device)
        g = lift64(model, W[:, 0])
        rs = []
        for k in range(1, H + 1):
            g = g @ K.T
            rs.append(model.to_std(W[:, k]).double() - g[:, :d])
        return torch.stack(rs, 1)  # (b, H, d)

    # the frozen model's average error on this data is not caused by u: center both sides (an intercept per k)
    probe = starts if len(starts) <= 50_000 else np.random.default_rng(seed).choice(starts, 50_000, replace=False)
    mean = torch.zeros(H, d, dtype=torch.float64, device=device)
    u_mean = torch.zeros(H, r, dtype=torch.float64, device=device)
    for i in range(0, len(probe), batch_size):
        mean += residuals(probe[i:i + batch_size]).sum(0)
        u_mean += split.inputs(probe[i:i + batch_size], H).double().sum(0).to(device)
    mean /= max(len(probe), 1)
    u_mean /= max(len(probe), 1)

    Cuu = torch.zeros(H, H, r, r, dtype=torch.float64, device=device)
    Cru = torch.zeros(n_docs, H, d, r, dtype=torch.float32, device=device)
    for i0 in range(0, len(starts), batch_size):
        st = starts[i0:i0 + batch_size]
        R = residuals(st) - mean
        U = split.inputs(st, H).double().to(device) - u_mean
        doc = split.doc_of[torch.as_tensor(st)].to(device)
        for i in range(H):
            Cru[:, i].index_add_(0, doc, torch.einsum("bkd,bkr->bdr", R[:, i:], U[:, :H - i]).float())
            for j in range(i, H):
                c = torch.einsum("bka,bkc->ac", U[:, j - i:H - i], U[:, :H - j])
                Cuu[i, j] += c
                if j != i:
                    Cuu[j, i] += c.T
    return {"Cuu": Cuu, "Cru": Cru, "H": H, "n": len(starts)}


class MultistepFit:
    """Closed-form B from ``multistep_moments``, shrunk toward the one-step B where rollouts carry no information."""

    def __init__(self, model, mom: dict, *, ridge: float = 1e-2):
        K, C, idx = linear_parts(model)
        self.idx, self.N, self.Cru = idx, model.N, mom["Cru"]
        H, r, n = mom["H"], mom["Cuu"].shape[-1], len(idx)
        M = [C]
        for _ in range(H - 1):
            M.append(M[-1] @ K)
        self.M = torch.stack(M)[:, :, idx]  # (H, d, n): C K^i on the non-constant coordinates
        A = torch.zeros(n * r, n * r, dtype=torch.float64, device=K.device)
        for i in range(H):
            for j in range(H):
                # row-major vec: vec(P B Q) = (P kron Q^T) vec(B)
                A += torch.kron((self.M[i].T @ self.M[j]).contiguous(), mom["Cuu"][i, j].contiguous())
        A = (A + A.T) / 2
        self.lam = ridge * float(torch.diagonal(A).mean())
        A.diagonal().add_(self.lam)
        self.L = torch.linalg.cholesky(A)

    def solve(self, B0: torch.Tensor, signs: torch.Tensor | None = None) -> torch.Tensor:
        """B0 (F, N, r): one-step fits for the same signs. Returns (F, N, r)."""
        F, _, r = B0.shape
        if signs is None:
            signs = torch.ones(1, self.Cru.shape[0])
        Cru = torch.einsum("fi,ihdr->fhdr", signs.to(self.Cru), self.Cru).double()
        rhs = torch.einsum("hdn,fhdr->fnr", self.M, Cru) + self.lam * B0[:, self.idx]
        sol = torch.cholesky_solve(rhs.reshape(F, -1).T, self.L).T.reshape(F, len(self.idx), r)
        B = torch.zeros(F, self.N, r, dtype=torch.float64, device=sol.device)
        B[:, self.idx] = sol
        return B


def random_signs(n: int, docs: int, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 2, (n, docs), generator=g).double() * 2 - 1


# ---------------------------------------------------------------------------
# Does K carry the effect of steering forward?
# ---------------------------------------------------------------------------

def ratio_ci(num: np.ndarray, den: np.ndarray, n_boot: int = 1000, seed: int = 0) -> list[float] | None:
    """[sum(num)/sum(den), 2.5%, 97.5%], resampling documents."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    if abs(den.sum()) < 1e-12:
        return None
    idx = np.random.default_rng(seed).integers(0, len(num), size=(n_boot, len(num)))
    D = den[idx].sum(1)
    b = num[idx].sum(1) / np.where(np.abs(D) < 1e-12, np.nan, D)
    lo, hi = np.nanquantile(b, [0.025, 0.975])
    return [float(num.sum() / den.sum()), float(lo), float(hi)]


@torch.no_grad()
def evaluate_control(model, Bs: dict[str, torch.Tensor], split: SteeredSplit, ks: list[int], *, n_behaviour: int,
                     strengths: list[float], main: str, max_starts: int | None = 200_000, batch_size: int = 2048,
                     device="cpu", seed: int = 0) -> dict:
    """Held-out test of the steering response at every horizon k, with bootstrap CIs over documents.

    y = z_{t+k} - C K^k g_t          what the uncontrolled model misses (steering effect + sampling noise)
    phi = sum_j C K^{k-1-j} B u_{t+j}   predicted steering effect

    slope  = <y, phi> / <phi, phi>   1 = steering does exactly what the model says, 0 = no such effect
    gain   = relative drop in squared error from adding phi
    seen_gain = the same for K^k g(z_seen_t), i.e. treating the edit as a jump of the state instead of an input
    """
    ks = sorted(int(k) for k in ks)
    H = max(ks)
    K, _, _ = linear_parts(model)
    d, n_docs = model.d, split.num_docs
    starts = WindowIndex(split, H, True).all_starts(1, max_starts, seed)
    acc: dict = defaultdict(lambda: torch.zeros(n_docs, dtype=torch.float64, device=device))
    levels = torch.tensor(strengths, dtype=torch.float64, device=device)
    for i in range(0, len(starts), batch_size):
        st = starts[i:i + batch_size]
        W = split.gather(st, [0] + ks).to(device)
        U = split.inputs(st, H).double().to(device)
        doc = split.doc_of[torch.as_tensor(st)].to(device)
        z_seen = split.z_seen[torch.as_tensor(st)].to(device)
        g, gs = lift64(model, W[:, 0]), lift64(model, z_seen)
        f = {n: torch.zeros_like(g) for n in Bs}
        u0 = U[:, 0].norm(dim=1)
        on = u0 > 1e-6
        subsets = {"all": torch.ones_like(u0), "on": on.double(),
                   "behaviour": (U[:, 0, :n_behaviour].norm(dim=1) > 1e-6).double(),
                   "random": (U[:, 0, n_behaviour:].norm(dim=1) > 1e-6).double()}
        nearest = (u0[:, None] - levels[None]).abs().argmin(1)
        for li, a in enumerate(strengths):
            subsets[f"strength={a:g}"] = (on & (nearest == li)).double()

        def add(key, val):
            acc[key].index_add_(0, doc, val)

        for k in range(1, H + 1):
            g, gs = g @ K.T, gs @ K.T
            for n, B in Bs.items():
                f[n] = f[n] @ K.T + U[:, k - 1] @ B.T
            if k not in ks:
                continue
            target = model.to_std(W[:, 1 + ks.index(k)]).double()
            y = target - g[:, :d]
            yy = y.pow(2).sum(1)
            err_seen = (target - gs[:, :d]).pow(2).sum(1)
            for s, w in subsets.items():
                add(("yy", s, k), yy * w)
                add(("seen", s, k), err_seen * w)
                for n in Bs:
                    if n != main and s != "all":
                        continue
                    phi = f[n][:, :d]
                    add(("yp", n, s, k), (y * phi).sum(1) * w)
                    add(("pp", n, s, k), phi.pow(2).sum(1) * w)
    a = {k: v.cpu().numpy() for k, v in acc.items()}
    out: dict = {"n_starts": int(len(starts)), "ks": ks, "models": {}, "subsets": {}, "seen_gain": {}, "input_gain": {}}
    for n in Bs:
        out["models"][n] = {
            "slope": {str(k): ratio_ci(a["yp", n, "all", k], a["pp", n, "all", k]) for k in ks},
            "gain": {str(k): ratio_ci(2 * a["yp", n, "all", k] - a["pp", n, "all", k], a["yy", "all", k]) for k in ks}}
    for s in [x for x in subsets if x != "all"]:
        out["subsets"][s] = {"slope": {str(k): ratio_ci(a["yp", main, s, k], a["pp", main, s, k]) for k in ks}}
    for k in ks:
        out["seen_gain"][str(k)] = ratio_ci(a["yy", "on", k] - a["seen", "on", k], a["yy", "on", k])
        out["input_gain"][str(k)] = ratio_ci(2 * a["yp", main, "on", k] - a["pp", main, "on", k], a["yy", "on", k])
    return out


# ---------------------------------------------------------------------------
# Reachability
# ---------------------------------------------------------------------------

def impulse_response(K: torch.Tensor, C: torch.Tensor, B: torch.Tensor, T: int) -> torch.Tensor:
    """C K^j B for j = 0..T-1: (T, d, r)."""
    out, X = [], B
    for _ in range(T):
        out.append(C @ X)
        X = K @ X
    return torch.stack(out)


def output_gramian(K, C, B, T: int) -> torch.Tensor:
    """W = sum_{j<T} (C K^j B)(C K^j B)^T: the z's reachable in T tokens with unit input energy are the ellipsoid of W."""
    P = impulse_response(K, C, B, T)
    return torch.einsum("jar,jbr->ab", P, P)


def reach_spectrum(W: torch.Tensor, cov: torch.Tensor, budget: float, T: int, floor: float = 1e-3) -> np.ndarray:
    """How far z can be pushed in T tokens with ||u|| = budget, per direction, in natural standard deviations.

    Descending singular values of budget sqrt(T) cov^{-1/2} W^{1/2}. 1 = one natural std along that direction.
    """
    w, Q = torch.linalg.eigh((cov + cov.T) / 2)
    w = w.clamp_min(floor * float(w.mean()))
    inv_sqrt = (Q / w.sqrt()) @ Q.T
    ev = torch.linalg.eigvalsh(inv_sqrt @ W @ inv_sqrt).clamp_min(0).flip(0)
    return (budget * math.sqrt(T) * ev.sqrt()).cpu().numpy()


@torch.no_grad()
def natural_stats(model, split: ZSplit, assigner, *, lag: int, max_starts: int = 200_000, n_states: int = 2000,
                  batch_size: int = 8192, device="cpu", seed: int = 0) -> dict:
    """Unsteered reference: covariance of z, per-cluster mean z and g, and cluster transitions after ``lag`` tokens."""
    starts = WindowIndex(split, lag, True).all_starts(1, max_starts, seed)
    d, N, Kc = model.d, model.N, assigner.K
    zero = lambda *s: torch.zeros(*s, dtype=torch.float64, device=device)  # noqa: E731
    ss, s_sum, cs, cg, cnt, trans = zero(d, d), zero(d), zero(Kc, d), zero(Kc, N), zero(Kc), zero(Kc * Kc)
    for i in range(0, len(starts), batch_size):
        W = split.gather(starts[i:i + batch_size], [0, lag]).to(device)
        s, g = model.to_std(W[:, 0]).double(), lift64(model, W[:, 0])
        c0, c1 = assigner.assign(W[:, 0]), assigner.assign(W[:, 1])
        ss += s.T @ s
        s_sum += s.sum(0)
        cs.index_add_(0, c0, s)
        cg.index_add_(0, c0, g)
        cnt.index_add_(0, c0, torch.ones_like(c0, dtype=torch.float64))
        trans.index_add_(0, c0 * Kc + c1, torch.ones_like(c0, dtype=torch.float64))
    n = max(len(starts), 1)
    mean = s_sum / n
    pick = np.random.default_rng(seed).choice(starts, min(n_states, len(starts)), replace=False)
    return {"mean": mean, "cov": ss / n - torch.outer(mean, mean), "count": cnt,
            "cluster_s": cs / cnt.clamp_min(1)[:, None], "cluster_g": cg / cnt.clamp_min(1)[:, None],
            "P": trans.reshape(Kc, Kc) / cnt.clamp_min(1)[:, None],
            "states": lift64(model, split.gather(np.sort(pick), [0])[:, 0].to(device)), "n": int(len(starts))}


def spearman(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3:
        return float("nan")

    def rank(x):
        _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
        top = np.cumsum(cnt)
        return (top - (cnt - 1) / 2.0)[inv]

    ra, rb = rank(a), rank(b)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def transition_energy(K, C, W: torch.Tensor, stats: dict, T: int, *, min_count: int = 200, eps_rel: float = 1e-2) -> dict:
    """Minimum input energy to go from cluster i to cluster j in T tokens, against how often it happens naturally."""
    keep = torch.nonzero(stats["count"] >= min_count)[:, 0]
    if len(keep) < 3:
        return {"n_clusters": int(len(keep)), "spearman_energy": None, "spearman_distance": None}
    KT = torch.linalg.matrix_power(K, T)
    end = stats["cluster_g"][keep] @ (C @ KT).T  # where cluster i drifts without input
    diff = stats["cluster_s"][keep][None] - end[:, None]  # (i, j, d)
    d = W.shape[0]
    inv = torch.linalg.inv(W + eps_rel * torch.trace(W) / d * torch.eye(d, dtype=W.dtype, device=W.device))
    E = torch.einsum("ijd,de,ije->ij", diff, inv, diff)
    dist = (stats["cluster_s"][keep][None] - stats["cluster_s"][keep][:, None]).norm(dim=-1)
    P = stats["P"][keep][:, keep]
    off = ~torch.eye(len(keep), dtype=torch.bool, device=E.device)
    return {"n_clusters": int(len(keep)), "spearman_energy": spearman(E[off].cpu(), P[off].cpu()),
            "spearman_distance": spearman(dist[off].cpu(), P[off].cpu())}


def mode_controllability(K, B, idx, states: torch.Tensor, budget: float, n_modes: int = 10) -> list[dict]:
    """Slowest Koopman modes phi_i = v_i^T g: timescale, and the push per token at ||u|| = budget in stds of phi_i."""
    Kd = K[idx][:, idx].cpu()
    vals, vecs = torch.linalg.eig(Kd.T)
    G = states[:, idx].cpu().to(torch.complex128)
    Bd = B[idx].cpu().to(torch.complex128)
    order = torch.argsort(vals.abs(), descending=True)
    out = []
    for i in order.tolist():
        if vals[i].imag < -1e-9:
            continue  # one of each conjugate pair
        phi = G @ vecs[:, i]
        std = float((phi - phi.mean()).abs().pow(2).mean().sqrt())
        a = float(vals[i].abs())
        out.append({"abs": a, "timescale": -1.0 / math.log(a) if 0 < a < 1 else float("inf"),
                    "push_per_token": budget * float((vecs[:, i] @ Bd).abs().pow(2).sum().sqrt()) / max(std, 1e-12)})
        if len(out) == n_modes:
            break
    return out


# ---------------------------------------------------------------------------
# Feedback control
# ---------------------------------------------------------------------------

def clip_norm(u: torch.Tensor, budget: float) -> torch.Tensor:
    return u * (budget / u.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp_max(1.0)


class MPCPlanner:
    """min_{u_0..u_{T-1}} sum_{k=1..T} ||C g_k - s*||^2 + rho sum_j ||u_j||^2, applying only u_0 = Lz s* - F g."""

    def __init__(self, K, C, B, T: int):
        P = impulse_response(K, C, B, T)
        _, d, r = P.shape
        S = torch.zeros(T * d, T * r, dtype=K.dtype, device=K.device)
        for k in range(1, T + 1):
            for j in range(k):
                S[(k - 1) * d:k * d, j * r:(j + 1) * r] = P[k - 1 - j]
        rows, X = [], C
        for _ in range(T):
            X = X @ K
            rows.append(X)
        self.Phi, self.S, self.StS = torch.cat(rows), S, S.T @ S
        self.T, self.d, self.r = T, d, r
        self.unit = float(torch.diagonal(self.StS).mean())

    def gain(self, rho: float) -> tuple[torch.Tensor, torch.Tensor]:
        """(F (r, N), Lz (r, d))."""
        A = self.StS + rho * torch.eye(self.T * self.r, dtype=self.S.dtype, device=self.S.device)
        first = torch.linalg.solve(A, self.S.T)[: self.r]
        return first @ self.Phi, first.reshape(self.r, self.T, self.d).sum(1)

    def gains(self, n: int = 25) -> list[tuple[float, torch.Tensor, torch.Tensor]]:
        return [(rho, *self.gain(rho)) for rho in (self.unit * np.logspace(-4, 4, n)).tolist()]


def tune_gain(gains: list, target: torch.Tensor, states: torch.Tensor, budget: float):
    """The least penalized gain whose typical ||u|| over natural ``states`` stays within the budget."""
    for rho, F, Lz in gains:
        u = (Lz @ target)[None] - states @ F.T
        if float(u.norm(dim=1).mean()) <= budget:
            break
    return rho, F, Lz @ target


def simulate_push(K, B, G0: torch.Tensor, F, offset, budget: float, steps: int, d: int) -> torch.Tensor:
    """Predicted mean shift of z (steps, d) under the feedback u = clip(offset - F g), relative to no steering."""
    g, base, out = G0, G0, []
    for _ in range(steps):
        u = clip_norm(offset[None] - g @ F.T, budget)
        g, base = g @ K.T + u @ B.T, base @ K.T
        out.append((g - base)[:, :d].mean(0))
    return torch.stack(out)


class KoopmanMPC:
    """Controller for ``steered_generate``: reads the clean z_t and returns u_t (random directions stay off)."""

    needs_z = True

    def __init__(self, model, F: torch.Tensor, offset: torch.Tensor, budget: float, r_total: int):
        self.model, self.F, self.offset, self.budget, self.r = model, F.float(), offset.float(), budget, r_total

    def __call__(self, n: int, z: torch.Tensor) -> torch.Tensor:
        g = self.model.lift(self.model.to_std(z.to(self.F.device)))
        u = clip_norm(self.offset[None] - g @ self.F.T, self.budget)
        full = torch.zeros(u.shape[0], self.r, device=u.device, dtype=u.dtype)
        full[:, : u.shape[1]] = u
        return full


# ---------------------------------------------------------------------------
# Closed-loop metrics
# ---------------------------------------------------------------------------

def per_doc_sums(model, assigner, runs: list[dict], burn_in: int, device) -> list[dict]:
    """Per steered document, over the generated tokens after ``burn_in``: standardized z and cluster labels,
    of the text alone and (``*_seen``) of the edited hidden states, the NLL, and the mean edit size."""
    def totals(z: np.ndarray):
        if not len(z):
            return np.zeros(model.d), np.zeros(assigner.K, dtype=int)
        z = torch.from_numpy(np.asarray(z, dtype=np.float32)).to(device)
        return (model.to_std(z).double().sum(0).cpu().numpy(),
                np.bincount(assigner.assign(z).cpu().numpy(), minlength=assigner.K))

    out = []
    for r in runs:
        P = r["prefix_length"] + burn_in
        s_sum, labels = totals(r["z"][P:])
        s_seen, labels_seen = totals(r["z_seen"][P:])
        out.append({"n": max(len(r["z"]) - P, 0), "s_sum": s_sum, "labels": labels, "s_sum_seen": s_seen,
                    "labels_seen": labels_seen, "nll": float(np.sum(r["nll"][P:])),
                    "u": float(np.linalg.norm(r["u"][r["prefix_length"] - 1:-1], axis=1).mean())
                    if len(r["u"]) > r["prefix_length"] else 0.0})
    return out


def pooled_mean(docs: list[dict]) -> np.ndarray:
    return np.sum([x["s_sum"] for x in docs], 0) / max(sum(x["n"] for x in docs), 1)


def target_metrics(docs: list[dict], target: np.ndarray, base_mean: np.ndarray, cluster: int, *, seed: int = 0) -> dict:
    """progress: 0 = where unsteered text sits, 1 = the target's mean z, along the line between them (mean over tokens)."""
    w = target - base_mean
    n = np.array([x["n"] for x in docs], float)
    proj = np.array([x["s_sum"] @ w - x["n"] * (base_mean @ w) for x in docs]) / float(w @ w)
    occ = np.array([x["labels"][cluster] for x in docs], float)
    return {"progress": ratio_ci(proj, n, seed=seed), "occupancy": ratio_ci(occ, n, seed=seed)}


def average_progress(runs: list[list[dict]], targets: list[np.ndarray], base: list[dict], *, key: str = "s_sum",
                     n_boot: int = 1000, seed: int = 0) -> np.ndarray | None:
    """Progress averaged over targets (``runs[i]`` was steered to ``targets[i]``): the estimate, then its
    bootstrap replicates, (1 + n_boot,). None if a run has no ``key``.

    Runs share their prompts, so prompts are resampled jointly for all targets and for the unsteered
    text. Results with the same seed can therefore be subtracted to compare two methods.
    """
    if any(key not in x for docs in runs for x in docs):
        return None
    m = len(base)
    if any(len(docs) != m for docs in runs):
        raise ValueError("every run needs the same prompts")
    W = np.vstack([np.ones(m), np.random.default_rng(seed).multinomial(m, np.full(m, 1 / m), size=n_boot)])
    base_mean = pooled_mean(base)

    def along(docs, k, w):
        n = W @ np.array([x["n"] for x in docs], float)
        return W @ np.array([x[k] @ w for x in docs]) / np.where(n > 0, n, np.nan)

    total = np.zeros(1 + n_boot)
    for docs, target in zip(runs, targets):
        w = target - base_mean
        total += (along(docs, key, w) - along(base, "s_sum", w)) / float(w @ w)
    return total / len(runs)


def interval(x: np.ndarray | None) -> list[float] | None:
    """[estimate, 2.5%, 97.5%] from ``average_progress`` or a difference of two of them."""
    return None if x is None else [float(x[0]), *(float(q) for q in np.nanquantile(x[1:], [0.025, 0.975]))]
