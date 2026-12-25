"""CPU tests for steering as a control input (koopman/steering.py, koopman/control.py, run_control.sh).

* the streaming encoder and the steered generator against direct recomputation on a tiny LLM;
* the fit of B, the held-out slopes, reachability and the feedback controller on a known linear system;
* run_control.sh end to end on the tiny LLM.

Run: python -m pytest tests/test_control.py -q
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tests", ROOT / "scripts" / "koopman"):
    sys.path.insert(0, str(p))

from test_koopman import (D, WORDS, reference_z, run_script, tiny_llm, tiny_ret_checkpoint, write_arrow,  # noqa: E402
                          write_cfg, write_z_split)

R = 3  # inputs of the synthetic system


# ---------------------------------------------------------------------------
# Steered generation
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from koopman.steering import load_llm_and_encoder
    root = tmp_path_factory.mktemp("tiny")
    llm = tiny_llm(root)
    ckpt = tiny_ret_checkpoint(root, cache_dir=root / "unused", llm_name=str(llm), layer=1)
    return {"root": root, "llm": llm, "ckpt": ckpt, "loaded": load_llm_and_encoder(ckpt, ckpt.parent / "config.yaml", "cpu")}


@pytest.mark.parametrize("proj", ["end", "begin"])
def test_streaming_encoder_matches_full_context(proj):
    from ret.config import EncoderConfig
    from ret.models.encoders import build_encoder
    from koopman.steering import StreamingEncoder
    torch.manual_seed(0)
    enc = build_encoder(16, EncoderConfig(type="transformer", z_dim=D, num_heads=2, num_layers=2, proj_position=proj)).eval()
    lens, T0, T = [5, 9, 3], 9, 14  # prompt lengths, first chunk, total
    h = torch.randn(3, T, 16)
    mask = torch.zeros(3, T0, dtype=torch.long)
    for b, n in enumerate(lens):
        mask[b, T0 - n:] = 1
    stream = StreamingEncoder(enc, mask)
    z = torch.cat([stream.step(h[:, :T0]), stream.step(h[:, T0:T0 + 1]), stream.step(h[:, T0 + 1:])], 1)
    assert torch.isfinite(z).all()
    for b, n in enumerate(lens):
        with torch.no_grad():
            ref = enc(h[b:b + 1, T0 - n:])[0][0]
        assert torch.allclose(z[b, T0 - n:], ref, atol=1e-4)


def test_steered_generation_is_aligned(tiny):
    """Greedy tokens and z must match a direct forward pass with V u_t added at the recorded positions."""
    from koopman.steering import OpenLoop, encode_steered_docs, steered_generate
    model, layer, _tok, pad, dev, enc = tiny["loaded"]
    rng = np.random.default_rng(0)
    prefixes = [rng.integers(2, 42, size=n) for n in (4, 11, 7)]
    V = torch.randn(16, R)
    u = rng.normal(size=(3, 12, R)).astype(np.float32) * 2
    kw = dict(max_new=12, temperature=0.0, pad_id=pad, device=dev, seed=0)
    docs = steered_generate(model, layer, prefixes, V, OpenLoop(u), **kw)
    plain = steered_generate(model, layer, prefixes, V, OpenLoop(np.zeros_like(u)), **kw)
    assert any(not np.array_equal(a["ids"], b["ids"]) for a, b in zip(docs, plain))
    for b, d in enumerate(docs):
        P, L = d["prefix_length"], len(d["ids"])
        assert P == len(prefixes[b]) and np.array_equal(d["ids"][:P], prefixes[b])
        assert np.allclose(d["u"][P - 1:L - 1], u[b, :L - P]) and not d["u"][:P - 1].any() and not d["u"][-1].any()

        def edit(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            h = h + (torch.from_numpy(d["u"]) @ V.T)[None]
            return (h, *out[1:]) if isinstance(out, tuple) else h

        handle = layer.register_forward_hook(edit)
        with torch.no_grad():
            logits = model(torch.from_numpy(d["ids"])[None]).logits[0]
        handle.remove()
        assert np.array_equal(logits[P - 1:L - 1].argmax(-1).numpy(), d["ids"][P:])
    enc_docs = encode_steered_docs(model, layer, enc, docs, V, pad_id=pad, device=dev)
    for d, e in zip(docs, enc_docs):
        P = d["prefix_length"]
        assert np.allclose(e["z"], reference_z(tiny["llm"], tiny["ckpt"], d["ids"]).numpy(), atol=1e-4)
        assert np.allclose(e["z"][:P - 1], e["z_seen"][:P - 1], atol=1e-4)
        assert not np.allclose(e["z"][P - 1], e["z_seen"][P - 1], atol=1e-4)
        with torch.no_grad():
            lp = model(torch.from_numpy(d["ids"])[None]).logits[0].float().log_softmax(-1)
        ref = -lp[:-1].gather(1, torch.from_numpy(d["ids"][1:])[:, None])[:, 0].numpy()
        assert np.allclose(e["nll"][1:], ref, atol=1e-3)


def test_controller_sees_clean_z(tiny):
    from koopman.steering import steered_generate
    model, layer, _tok, pad, dev, enc = tiny["loaded"]
    rng = np.random.default_rng(1)
    prefixes = [rng.integers(2, 42, size=n) for n in (6, 13)]
    V, seen = torch.randn(16, R), []

    class Record:
        needs_z = True

        def __call__(self, n, z):
            seen.append(z.clone())
            return torch.full((z.shape[0], R), 0.7)

    docs = steered_generate(model, layer, prefixes, V, Record(), max_new=8, temperature=1.0, pad_id=pad, device=dev,
                            seed=3, encoder=enc)
    for b, d in enumerate(docs):
        P, L = d["prefix_length"], len(d["ids"])
        got = torch.stack([seen[n][b] for n in range(L - P)])  # z of positions P-1 .. L-2
        assert torch.allclose(got, reference_z(tiny["llm"], tiny["ckpt"], d["ids"])[P - 1:L - 1], atol=1e-4)


def test_excitation_and_directions():
    from koopman.steering import behaviour_directions, excitation
    u = excitation(200, 64, 4, 2, strengths=[0.1, 0.5], holds=[1, 8], p_off=0.25, p_random=0.3,
                   rng=np.random.default_rng(0))
    n = np.linalg.norm(u, axis=2)
    assert set(np.unique(n.astype(np.float64).round(4))) == {0.0, 0.1, 0.5}
    assert not ((np.abs(u[..., :4]).sum(2) > 0) & (np.abs(u[..., 4:]).sum(2) > 0)).any()
    assert 0.15 < (n == 0).mean() < 0.35 and np.abs(u.mean((0, 1))).max() < 0.02
    means = torch.randn(6, 32) * torch.tensor([3.0] + [1.0] * 5)[:, None]
    counts = torch.full((6,), 100.0)
    d = behaviour_directions(means * 100, counts, 5, 2, scale=7.0)
    V = d["V"].double()
    assert torch.allclose(V.T @ V, 49 * torch.eye(7, dtype=torch.float64), atol=1e-3)
    back = d["cluster_coeff"].double() @ V[:, :5].T  # five directions hold all differences of six means
    assert torch.allclose(back, (means - means.mean(0)).double(), atol=1e-3)


# ---------------------------------------------------------------------------
# Known linear system: s_{t+1} = A s_t + B u_t + noise
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def linear_system(tmp_path_factory):
    from koopman.control import SteeredSplit
    from koopman.forecasters import LinearKoopmanForecaster
    from koopman.steering import excitation
    root = tmp_path_factory.mktemp("linear")
    rng = np.random.default_rng(0)
    Q = np.linalg.qr(rng.normal(size=(D, D)))[0]
    A = Q @ np.diag(np.linspace(0.5, 0.95, D)) @ Q.T
    B = rng.normal(size=(D, R))
    mean, std = rng.normal(size=D), np.linspace(0.5, 2.0, D)
    model = LinearKoopmanForecaster(D)
    model.set_stats(torch.from_numpy(mean), torch.from_numpy(std))
    K = torch.eye(D + 1)
    K[:D, :D] = torch.from_numpy(A).float()
    model.K.copy_(K)

    def simulate(n_docs, name, noise):
        docs, us, P, L = [], [], 5, 90
        ex = excitation(n_docs, L - P, 2, 1, strengths=[0.1, 0.5], holds=[1, 4, 16], p_off=0.25, p_random=0.3, rng=rng)
        for i in range(n_docs):
            u = np.zeros((L, R))
            u[P - 1:L - 1] = ex[i]
            s = np.zeros((L, D))
            s[0] = rng.normal(size=D)
            for t in range(L - 1):
                s[t + 1] = A @ s[t] + B @ u[t] + noise * rng.normal(size=D)
            docs.append(s * std + mean)
            us.append(u.astype(np.float32))
        write_z_split(root / name, docs, prompt_lengths=[P] * n_docs)
        np.save(root / name / "u.npy", np.concatenate(us))
        np.save(root / name / "z_seen.npy", np.concatenate(docs).astype(np.float32))
        np.save(root / name / "nll.npy", np.ones(n_docs * L, dtype=np.float32))
        return SteeredSplit(root / name)

    return {"model": model, "A": torch.from_numpy(A), "B": torch.from_numpy(B), "fit": simulate(150, "fit", 0.3),
            "eval": simulate(60, "eval", 0.3), "clean": simulate(20, "clean", 0.0)}


def test_fit_recovers_B(linear_system):
    from koopman.control import MultistepFit, multistep_moments, onestep_moments, random_signs, solve_onestep
    m, B = linear_system["model"], linear_system["B"]
    B1 = solve_onestep(onestep_moments(m, linear_system["fit"]), m.const_index)
    assert B1.shape == (1, D + 1, R) and not B1[0, D].any()
    assert torch.allclose(B1[0, :D], B, atol=0.08)
    fit = MultistepFit(m, multistep_moments(m, linear_system["fit"], 6))
    assert torch.allclose(fit.solve(B1)[0, :D], B, atol=0.12)
    signs = random_signs(4, linear_system["fit"].num_docs)
    null = fit.solve(solve_onestep(onestep_moments(m, linear_system["fit"]), m.const_index, signs=signs), signs)
    assert float(null.norm(dim=(1, 2)).max()) < 0.4 * float(B.norm())
    # rollout equations alone (no help from the one-step fit), without noise
    exact = MultistepFit(m, multistep_moments(m, linear_system["clean"], 6), ridge=1e-9).solve(torch.zeros(1, D + 1, R))
    assert torch.allclose(exact[0, :D], B, atol=1e-2)


def test_slopes(linear_system):
    from koopman.control import evaluate_control
    m = linear_system["model"]
    B = torch.zeros(D + 1, R, dtype=torch.float64)
    B[:D] = linear_system["B"]
    res = evaluate_control(m, {"multistep": B, "half": B / 2}, linear_system["eval"], [1, 4, 16], n_behaviour=2,
                           strengths=[0.1, 0.5], main="multistep")
    for k in ("1", "4", "16"):
        mid, lo, hi = res["models"]["multistep"]["slope"][k]
        assert lo <= mid <= hi and abs(mid - 1) < 0.15
        assert abs(res["models"]["half"]["slope"][k][0] - 2 * mid) < 1e-6
        assert res["input_gain"][k][0] > 0.02
        assert abs(res["seen_gain"][k][0]) < 1e-3  # z_seen = z here
    assert set(res["subsets"]) == {"on", "behaviour", "random", "strength=0.1", "strength=0.5"}


def test_reachability_and_feedback(linear_system):
    from koopman.control import (KoopmanMPC, MPCPlanner, linear_parts, output_gramian, reach_spectrum, simulate_push,
                                 tune_gain)
    m = linear_system["model"]
    K, C, idx = linear_parts(m)
    assert idx.tolist() == list(range(D))
    B = torch.zeros(D + 1, R, dtype=torch.float64)
    B[:D] = linear_system["B"]
    eye = torch.eye(D, dtype=torch.float64)
    assert (reach_spectrum(output_gramian(K, C, B, 1), eye, 1.0, 1) > 1e-6).sum() == R  # one token: rank of B
    assert (reach_spectrum(output_gramian(K, C, B, 8), eye, 1.0, 8) > 1e-6).sum() == D
    states = torch.cat([torch.randn(200, D, dtype=torch.float64), torch.ones(200, 1, dtype=torch.float64)], 1)
    u_star = torch.tensor([0.5, -0.4, 0.3], dtype=torch.float64)
    target = torch.linalg.solve(eye - linear_system["A"], linear_system["B"] @ u_star)  # a holdable state
    _, F, offset = tune_gain(MPCPlanner(K, C, B, 12).gains(), target, states, 50.0)
    end = simulate_push(K, B, states, F, offset, 50.0, 80, D)[-1]
    assert float((end - target).norm() / target.norm()) < 0.1
    ctrl = KoopmanMPC(m, F, offset, budget=0.2, r_total=5)
    u = ctrl(0, torch.randn(4, D))
    assert u.shape == (4, 5) and not u[:, R:].any() and float(u.norm(dim=1).max()) <= 0.2 + 1e-5


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------

def test_run_control_end_to_end(tiny, tmp_path):
    pytest.importorskip("datasets")
    import export_z
    rng = np.random.default_rng(5)
    data = tmp_path / "arrow"
    sizes = {"train": 30, "val": 24, "test": 16}
    for s, n in sizes.items():
        texts = [" ".join(rng.choice(WORDS, size=int(rng.integers(40, 90)))) for _ in range(n)]
        write_arrow(data / s, texts, [int(rng.integers(3, 9)) for _ in texts])
    data_cfg = {"llm": {"name": str(tiny["llm"]), "layer_index": 1, "hidden_dim": 16, "dtype": "float32"},
                "data": {"mode": "document", "hf_dataset": None, "local_dir": str(data), "max_seq_length": 128,
                         "scaffolding": "raw"}}
    (tmp_path / "data_cfg.yaml").write_text(yaml.safe_dump(data_cfg))
    z = tmp_path / "z"
    export_z.main(["--checkpoint", str(tiny["ckpt"]), "--data-config", str(tmp_path / "data_cfg.yaml"), "--out-dir", str(z),
                   "--splits", *sizes, "--max-docs", *[f"{s}={n}" for s, n in sizes.items()], "--device", "cpu"])
    cfg = write_cfg(tmp_path, z)
    run_script("fit_baselines.py", str(cfg), "--only", "dmd")
    model = next((tmp_path / "exp").rglob("dmd/model.pt"))
    gen = "--device cpu --batch-size 8 --max-prefix 60 --max-offset 20"
    env = {**os.environ, "CFG": str(cfg), "PY": sys.executable, "MODEL": str(model),
           "EXCITE_ARGS": f"{gen} --n-fit 24 --n-eval 16 --max-new 48 --n-dirs 3 --n-random 2 --min-cluster-tokens 5 "
                          "--strengths 0.5 2.0 --holds 1 8 --temperature 1.0",
           "FIT_ARGS": "--device cpu --fit-horizon 4 --ks 1 2 8 --reach-tokens 4 --n-null 5 --min-count 5 --budget 1.0",
           "LOOP_ARGS": f"{gen} --n-targets 2 --n-prompts 12 --max-new 24 --burn-in 2 --plan-tokens 4 --temperature 1.0"}

    def run():
        r = subprocess.run(["bash", "scripts/koopman/run_control.sh", "all"], cwd=str(ROOT), env=env, capture_output=True,
                           text=True)
        assert r.returncode == 0, f"{r.stdout[-3000:]}\n{r.stderr[-6000:]}"
        return r.stdout + r.stderr

    run()
    out = tmp_path / "exp" / "control"
    for f in ("directions.pt", "control.pt", "control_fit.md", "steering_response.png", "reachable_directions.png",
              "closed_loop.md", "closed_loop.png", "closed_loop_samples.md"):
        assert (out / f).stat().st_size > 0, f
    fit = json.loads((out / "control_fit.json").read_text())
    assert fit["n_behaviour"] == 3 and fit["n_random"] == 2
    assert len(fit["response"]["models"]["multistep"]["slope"]) == 3
    loop = json.loads((out / "closed_loop.json").read_text())
    assert set(loop["summary"]) == {"none", "random", "vector", "mpc"} and len(loop["targets"]) == 2
    assert abs(loop["summary"]["none"]["progress"]) < 1e-6 and loop["summary"]["none"]["edit"] == 0
    for c in ("random", "vector", "mpc"):
        assert 0 < loop["summary"][c]["edit"] <= 1.0 + 1e-4
    # resubmitting repeats nothing
    before = {p: p.stat().st_mtime_ns for p in out.rglob("*.pt")}
    text = run()
    assert "Steered splits already exist" in text and "fit: done" in text and "Loading the LLM" not in text
    assert before == {p: p.stat().st_mtime_ns for p in out.rglob("*.pt")}
