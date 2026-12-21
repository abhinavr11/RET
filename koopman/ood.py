"""Out-of-distribution evaluation helpers.

* ``distribution_shift``: how far a split's z distribution is from the train split's;
* ``refit_operator``: a copy of a linear Koopman model whose K is refit on new data
  (lifting and readout unchanged), to separate "the lifting does not transfer" from
  "the dynamics changed";
* ``useful_horizon``: the largest k at which R^2(k) stays above a threshold;
* ``seed_group`` / ``aggregate_seeds``: mean and std over runs that differ only in seed.
"""
from __future__ import annotations

import copy
import math
import re

import numpy as np
import torch

from koopman.data import WindowIndex, ZSplit


# ---------------------------------------------------------------------------
# Distribution shift
# ---------------------------------------------------------------------------

def _sqrtm_psd(m: torch.Tensor) -> torch.Tensor:
    w, v = torch.linalg.eigh((m + m.T) / 2)
    return (v * w.clamp_min(0).sqrt()) @ v.T


def _sample_z(split: ZSplit, n: int, seed: int, exclude_prompt: bool) -> torch.Tensor:
    if not exclude_prompt:
        return split.sample_tokens(n, seed=seed)
    idx = WindowIndex(split, 0, exclude_prompt=True)
    return split.gather(idx.sample(min(n, idx.total), np.random.default_rng(seed)), [0])[:, 0]


@torch.no_grad()
def distribution_shift(train: ZSplit, other: ZSplit, *, max_tokens: int = 200_000, seed: int = 0,
                       exclude_prompt: bool = False) -> dict:
    """Shift of ``other``'s z distribution relative to ``train`` (both standardized with train stats).

    frechet      Frechet distance between Gaussian fits, / d  (0 = same mean and covariance)
    mahalanobis  mean squared Mahalanobis distance of ``other`` tokens under the train Gaussian, / d
                 (about 1 for in-distribution data)
    mean_shift   ||mu_other - mu_train||^2 / d

    With ``exclude_prompt`` only tokens at or after each document's prompt_length are sampled.
    """
    a = _sample_z(train, max_tokens, seed, exclude_prompt).double().cpu()
    b = _sample_z(other, max_tokens, seed + 1, exclude_prompt).double().cpu()
    mu, sd = a.mean(0), a.std(0).clamp_min(1e-8)
    a, b = (a - mu) / sd, (b - mu) / sd
    d = a.shape[1]
    mu_a, mu_b = a.mean(0), b.mean(0)
    ca = torch.cov(a.T)
    cb = torch.cov(b.T)
    sa = _sqrtm_psd(ca)
    cross = _sqrtm_psd(sa @ cb @ sa)
    frechet = float((mu_a - mu_b).pow(2).sum() + torch.trace(ca + cb - 2 * cross))
    ridge = 1e-6 * float(torch.trace(ca)) / d
    prec = torch.linalg.inv(ca + ridge * torch.eye(d, dtype=ca.dtype))
    db = b - mu_a
    maha = float(((db @ prec) * db).sum(1).mean())
    return {
        "frechet": max(frechet, 0.0) / d,
        "mahalanobis": maha / d,
        "mean_shift": float((mu_a - mu_b).pow(2).sum()) / d,
        "n_train_tokens": int(a.shape[0]),
        "n_tokens": int(b.shape[0]),
    }


# ---------------------------------------------------------------------------
# Refit only K
# ---------------------------------------------------------------------------

def can_refit(model) -> bool:
    if getattr(model, "kind", None) == "linear_koopman":
        return True
    if getattr(model, "kind", None) == "deep_koopman":
        return model.operator_kind in ("dense", "lstsq")
    return False


def _set_koopman_matrix(model, K: torch.Tensor) -> None:
    if model.kind == "linear_koopman":
        model.K.copy_(K)
    elif model.operator_kind == "dense":
        model.operator.weight.data.copy_(K)
    elif model.operator_kind == "lstsq":
        model.operator.K.copy_(K)
    else:  # pragma: no cover - guarded by can_refit
        raise ValueError(f"cannot set K on {model.kind}/{getattr(model, 'operator_kind', None)}")


@torch.no_grad()
def refit_operator(model, split: ZSplit, *, ridge: float = 1e-3, max_pairs: int | None = 2_000_000,
                   exclude_prompt: bool = False, batch_size: int = 8192, device="cuda", seed: int = 0):
    """Copy of ``model`` with K refit on the one-step pairs of ``split``, shrunk toward the old K.

        K = argmin_K  sum_t ||g(z_{t+1}) - K g(z_t)||^2 + lam ||K - K_old||_F^2,
        lam = ridge * mean(diag(G^T G))

    The lifting g and the readout are kept, so a gain from the refit means the lifting still
    spans the new dynamics and only the operator changed. The constant row stays e_const.
    """
    if not can_refit(model):
        raise ValueError(f"refit_operator: unsupported model kind {model.kind!r}")
    new = copy.deepcopy(model).to(device).eval()
    N, ci = new.N, new.const_index
    A = torch.zeros(N, N, dtype=torch.float64, device=device)
    Bm = torch.zeros(N, N, dtype=torch.float64, device=device)
    starts = WindowIndex(split, 1, exclude_prompt).all_starts(1, max_pairs, seed)
    for i in range(0, len(starts), batch_size):
        W = split.gather(starts[i:i + batch_size], [0, 1]).to(device)
        G = new.lift(new.to_std(W[:, 0])).double()
        Gp = new.lift(new.to_std(W[:, 1])).double()
        A += G.T @ G
        Bm += G.T @ Gp
    K_old = new.koopman_matrix().detach().double().to(device)
    lam = ridge * float(torch.diagonal(A).mean())
    eye = torch.eye(N, dtype=A.dtype, device=device)
    K = torch.linalg.solve(A + lam * eye, Bm + lam * K_old.T).T.contiguous()
    if ci is not None:
        K[ci] = 0.0
        K[ci, ci] = 1.0
    _set_koopman_matrix(new, K.float())

    idx = new.dynamic_index().to(device)

    def rho(M):
        return float(torch.linalg.eigvals(M.index_select(0, idx).index_select(1, idx)).abs().max())

    info = {"pairs": int(len(starts)), "lambda": lam, "ridge": ridge,
            "spectral_radius_before": rho(K_old), "spectral_radius": rho(K),
            "relative_change": float((K - K_old).norm() / K_old.norm().clamp_min(1e-12))}
    return new, info


# ---------------------------------------------------------------------------
# Useful horizon
# ---------------------------------------------------------------------------

def useful_horizon(horizon: dict, threshold: float = 0.5, metric: str = "r2") -> float | None:
    """Largest k with metric(k) >= threshold, interpolated linearly in log2(k) between grid points.

    ``horizon`` maps k (int or str) -> {metric: value}. Returns 0.0 if the metric is already below
    the threshold at the smallest k, inf if it never drops below on the grid, None without data.
    """
    pts = []
    for k, row in horizon.items():
        v = row.get(metric) if isinstance(row, dict) else None
        if isinstance(v, (int, float)) and math.isfinite(v):
            pts.append((int(k), float(v)))
    pts.sort()
    if not pts:
        return None
    if pts[0][1] < threshold:
        return 0.0
    for (ka, va), (kb, vb) in zip(pts, pts[1:]):
        if vb < threshold:
            la, lb = math.log2(ka), math.log2(kb)
            f = (va - threshold) / (va - vb)
            return float(2 ** (la + f * (lb - la)))
    return math.inf


def format_horizon(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    if math.isinf(v):
        return "beyond grid"
    return f"{v:.1f}"


# ---------------------------------------------------------------------------
# Seeds
# ---------------------------------------------------------------------------

_SEED_RE = re.compile(r"_s(\d+)$")


def seed_group(name: str) -> tuple[str, int]:
    """'N512_dense_linear_fixed_H32_s1' -> ('N512_dense_linear_fixed_H32', 1); no suffix = seed 0."""
    m = _SEED_RE.search(name)
    if m:
        return name[: m.start()], int(m.group(1))
    return name, 0


def aggregate_seeds(results: dict, ks: list[int], threshold: float = 0.5) -> list[dict]:
    """Mean / std over seeds of the one-step all-pairs R^2, R^2(k) and the useful horizon.

    ``results`` is eval_horizon's {model name: result dict}. Rows are sorted by mean R^2(1).
    """
    groups: dict[str, list[str]] = {}
    for name in results:
        groups.setdefault(seed_group(name)[0], []).append(name)
    rows = []
    for g, names in groups.items():
        def vals(get):
            out = [get(results[n]) for n in names]
            return [float(v) for v in out if isinstance(v, (int, float)) and math.isfinite(float(v))]

        row = {"group": g, "n": len(names), "seeds": sorted(seed_group(n)[1] for n in names),
               "family": results[names[0]].get("family")}
        series = {"r2_onestep_allpairs": vals(lambda r: r.get("r2_onestep_allpairs"))}
        for k in ks:
            series[f"r2_k{k}"] = vals(lambda r, k=k: r["horizon"].get(str(k), {}).get("r2"))
            series[f"mse_k{k}"] = vals(lambda r, k=k: r["horizon"].get(str(k), {}).get("mse"))
        hz = [useful_horizon(results[n]["horizon"], threshold) for n in names]
        hz = [h for h in hz if h is not None]
        series["useful_horizon"] = hz
        for key, v in series.items():
            if v and any(math.isinf(x) for x in v):
                row[key], row[key + "_std"] = math.inf, None
            elif v:
                row[key] = float(np.mean(v))
                row[key + "_std"] = float(np.std(v, ddof=1)) if len(v) > 1 else None
            else:
                row[key] = None
                row[key + "_std"] = None
        rows.append(row)
    rows.sort(key=lambda r: -(r["r2_onestep_allpairs"] if r["r2_onestep_allpairs"] is not None else -9))
    return rows


def format_mean_std(m, s, digits: int = 4) -> str:
    if m is None:
        return "–"
    if isinstance(m, float) and math.isinf(m):
        return "beyond grid"
    return f"{m:.{digits}f}" + (f" ± {s:.{digits}f}" if s is not None else "")
