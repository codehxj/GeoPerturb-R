"""Prespecified nested Tahoe budgets and exploratory geometry-guided analysis.

The 45-drug test set was inspected in earlier work; all results here are exploratory.
No test target is used in fitting, hyperparameter choice, or gating.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SRC = HERE / "tahoe_external"
OUT = HERE / "systematic_extension" / "tahoe"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = (13, 42, 2026, 3407, 20261119)
BUDGETS = (5, 10, 20, 30, 35)
RANKS = (1, 2, 4, 8, 16, 24, "full")
ALPHAS = (0.01, 0.1, 1.0, 10.0)
LAMBDAS = (0.25, 0.5, 1.0)


def dual(X, Y, alpha):
    return np.linalg.solve(X @ X.T + alpha * np.eye(len(X)), Y)


def mse(y, p):
    return np.mean((y - p) ** 2, axis=1)


def geometry(e, c, q):
    pe = (e @ q.T) @ q
    pc = (c @ q.T) @ q
    total = np.mean(e * e, axis=1)
    inside = np.mean(pe * pe, axis=1)
    gain = (2 * np.sum(e * pc, axis=1) - np.sum(pc * pc, axis=1)) / e.shape[1]
    cos = np.sum(pe * pc, axis=1) / np.maximum(np.linalg.norm(pe, axis=1) * np.linalg.norm(pc, axis=1), 1e-15)
    ratio = np.linalg.norm(pc, axis=1) / np.maximum(np.linalg.norm(pe, axis=1), 1e-15)
    return total, inside, gain, cos, ratio, pc


def main():
    lock = json.loads((SRC / "subset_lock.json").read_text())
    rows = pd.read_csv(SRC / "locked_rows.csv")
    z = np.load(SRC / "selected_delta_p.npy", mmap_mode="r")
    contexts = lock["contexts"]
    split = lock["split"]
    lookup = {(r.drug, r.context): i for i, r in rows.iterrows()}
    values = {d: np.stack([np.asarray(z[lookup[d, b]], dtype=np.float64) for b in contexts])
              for d in sum(split.values(), [])}
    records, geom_rows, selected, full_checks = [], [], [], []
    for seed in SEEDS:
        order = list(np.random.default_rng(seed).permutation(split["train"]))
        for budget in BUDGETS:
            names = order[:budget]
            for bi, b in enumerate(contexts):
                tr = np.stack([values[d] for d in names])
                x = np.mean(np.delete(tr, bi, axis=1), axis=1)
                y = tr[:, bi]
                scale = float(np.sum(x * y) / max(np.sum(x * x), 1e-15))
                residual = y - scale * x
                _, singular, vt = np.linalg.svd(residual, full_matrices=False)
                rank = int(np.sum(singular > max(residual.shape) * np.finfo(float).eps * singular[0]))
                qfull = vt[:rank]
                sets = {}
                for part in ("dev", "test"):
                    v = np.stack([values[d] for d in split[part]])
                    sets[part] = (v, np.mean(np.delete(v, bi, axis=1), axis=1), v[:, bi])
                dv, dx, dy = sets["dev"]
                tv, tx, ty = sets["test"]
                for drug, base, pred in zip(split["test"], mse(ty, scale * tx), mse(ty, tx)):
                    records.extend((dict(seed=seed, budget=budget, target=b, drug=drug, model="source_scaling", mse=float(base)),
                                    dict(seed=seed, budget=budget, target=b, drug=drug, model="source_average", mse=float(pred))))
                dgram, tgram = dx @ x.T, tx @ x.T
                best_direct = None
                best_full = None
                rank_candidates = {}
                for alpha in ALPHAS:
                    dcoef = dual(x, y, alpha)
                    ddev = dgram @ dcoef
                    dscore = float(np.mean((dy - ddev) ** 2))
                    if best_direct is None or (dscore, alpha) < best_direct[:2]:
                        best_direct = (dscore, alpha, tgram @ dcoef)
                    coef = dual(x, residual, alpha)
                    dc = dgram @ coef
                    tc = tgram @ coef
                    for lam in LAMBDAS:
                        score = float(np.mean((dy - scale * dx - lam * dc) ** 2))
                        if best_full is None or (score, alpha, lam) < best_full[:3]:
                            best_full = (score, alpha, lam, dc * lam, tc * lam)
                        for label in RANKS:
                            k = rank if label == "full" else int(label)
                            if k > rank:
                                continue
                            q = qfull[:k]
                            pdev = (dc @ q.T) @ q
                            ptest = (tc @ q.T) @ q
                            rscore = float(np.mean((dy - scale * dx - lam * pdev) ** 2))
                            key = str(label)
                            old = rank_candidates.get(key)
                            if old is None or (rscore, alpha, lam) < old[:3]:
                                rank_candidates[key] = (rscore, alpha, lam, ptest * lam)
                _, da, dp = best_direct
                _, fa, fl, dc, tc = best_full
                selected.extend((dict(seed=seed, budget=budget, target=b, model="direct_ridge", alpha=da, lam=1),
                                 dict(seed=seed, budget=budget, target=b, model="geoperturb_r", alpha=fa, lam=fl)))
                dres, tres = dy - scale * dx, ty - scale * tx
                dtotal, dinside, dgain, _, _, _ = geometry(dres, dc, qfull)
                dev_cov = float(dinside.mean() / max(dtotal.mean(), 1e-15))
                dev_util = float(dgain.mean() / max(dinside.mean(), 1e-15))
                gate = float(dev_cov >= 0.2 and dev_util > 0)
                gamma = float(np.clip(np.sum(dres * dc) / max(np.sum(dc * dc), 1e-15), 0, 1))
                pred_map = {"direct_ridge": dp, "geoperturb_r": scale * tx + tc,
                            "geometry_gate": scale * tx + gate * tc,
                            "dev_error_amplitude": scale * tx + gamma * tc}
                for label, (_, ra, rl, rc) in rank_candidates.items():
                    pred_map["low_rank_" + label] = scale * tx + rc
                    selected.append(dict(seed=seed, budget=budget, target=b, model="low_rank_" + label,
                                         alpha=ra, lam=rl))
                for model, p in pred_map.items():
                    for drug, v in zip(split["test"], mse(ty, p)):
                        records.append(dict(seed=seed, budget=budget, target=b, drug=drug,
                                            model=model, mse=float(v)))
                # Fixed operator projection is retrospective, with no rank refit.
                for label in RANKS:
                    k = rank if label == "full" else int(label)
                    if k > rank:
                        continue
                    total, inside, gain, cos, ratio, pc = geometry(tres, tc, qfull[:k])
                    for i, drug in enumerate(split["test"]):
                        geom_rows.append(dict(seed=seed, budget=budget, target=b, drug=drug,
                            rank_label=str(label), rank=k, full_rank=rank, residual_energy=float(total[i]),
                            in_space_energy=float(inside[i]), gain=float(gain[i]),
                            within_error=float(np.mean(((tres[i] @ qfull[:k].T) @ qfull[:k] - pc[i]) ** 2)),
                            projected_prediction_mse=float(np.mean((tres[i] - pc[i]) ** 2)),
                            direction_cosine=float(cos[i]), magnitude_ratio=float(ratio[i])))
                full_checks.append(dict(seed=seed, budget=budget, target=b,
                    dev_coverage=dev_cov, dev_utilization=dev_util, gate=gate, gamma=gamma))
            print(f"Tahoe seed={seed} budget={budget} complete", flush=True)
    score = pd.DataFrame(records)
    geo = pd.DataFrame(geom_rows)
    score.to_csv(OUT / "condition_scores.csv", index=False)
    geo.to_csv(OUT / "fixed_operator_geometry.csv", index=False)
    pd.DataFrame(selected).to_csv(OUT / "dev_selection.csv", index=False)
    pd.DataFrame(full_checks).to_csv(OUT / "adaptation_decisions.csv", index=False)
    scale = score[score.model == "source_scaling"][["seed", "budget", "target", "drug", "mse"]].rename(columns={"mse": "scale_mse"})
    paired = score.merge(scale, on=["seed", "budget", "target", "drug"])
    paired["gain"] = paired.scale_mse - paired.mse
    summary = paired.groupby(["seed", "budget", "model"]).agg(
        mse=("mse", "mean"), scale_mse=("scale_mse", "mean"),
        condition_win_fraction=("gain", lambda x: float(np.mean(x > 0))),
        negative_transfer_fraction=("gain", lambda x: float(np.mean(x < 0)))).reset_index()
    summary["relative_gain"] = (summary.scale_mse - summary.mse) / summary.scale_mse
    summary.to_csv(OUT / "seed_budget_summary.csv", index=False)
    group = geo.groupby(["seed", "budget", "rank_label"])[["residual_energy", "in_space_energy", "gain", "within_error", "projected_prediction_mse", "direction_cosine", "magnitude_ratio"]].mean().reset_index()
    group["coverage"] = group.in_space_energy / group.residual_energy
    group["utilization"] = group.gain / group.in_space_energy
    group["relative_gain"] = group.gain / group.residual_energy
    group.to_csv(OUT / "geometry_summary.csv", index=False)
    print(summary[summary.model.isin(["geoperturb_r", "geometry_gate", "dev_error_amplitude", "source_scaling"])].groupby(["budget", "model"])[["mse", "relative_gain", "negative_transfer_fraction"]].agg(["mean", "std"]).to_string())


if __name__ == "__main__":
    main()
