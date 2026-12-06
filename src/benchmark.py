"""Drug-disjoint source-observed / target-unmeasured benchmark."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge


def load_effects(path: Path):
    if path.suffix == ".npz":
        z = np.load(path)
        drugs, backgrounds, genes = [z[k].astype(str).tolist() for k in ("drugs", "backgrounds", "genes")]
        values = z["effects"]
        if values.shape != (len(drugs), len(backgrounds), len(genes)):
            raise ValueError("Invalid effect array shape")
        effects = {(d, b): values[i, j].astype(float) for i, d in enumerate(drugs)
                   for j, b in enumerate(backgrounds) if np.isfinite(values[i, j]).all()}
        return effects, drugs, backgrounds, genes
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    required = {"drug", "background", "gene", "delta"}
    if not required.issubset(df):
        raise ValueError(f"Missing columns: {sorted(required - set(df))}")
    if df.duplicated(["drug", "background", "gene"]).any():
        raise ValueError("Duplicate drug/background/gene rows; aggregate replicates explicitly first")
    genes = sorted(df.gene.astype(str).unique())
    backgrounds = sorted(df.background.astype(str).unique())
    drugs = sorted(df.drug.astype(str).unique())
    if len(backgrounds) < 2 or len(drugs) < 5:
        raise ValueError("At least two backgrounds and five drugs are required")
    df = df.assign(drug=df.drug.astype(str), background=df.background.astype(str), gene=df.gene.astype(str))
    wide = df.pivot(index=["drug", "background"], columns="gene", values="delta").reindex(columns=genes)
    if wide.isna().any(axis=1).any():
        raise ValueError("Incomplete gene vectors detected; use a common measured gene universe")
    return {(d, b): wide.loc[(d, b)].to_numpy(dtype=float) for d, b in wide.index}, drugs, backgrounds, genes


def split_drugs(drugs, seed, fractions=(0.6, 0.2, 0.2)):
    rng = np.random.default_rng(seed)
    order = rng.permutation(drugs).tolist()
    n = len(order)
    a = max(1, int(n * fractions[0]))
    b = max(a + 1, int(n * (fractions[0] + fractions[1])))
    if b >= n:
        raise ValueError("Too few drugs for three nonempty splits")
    return {"train": order[:a], "dev": order[a:b], "test": order[b:]}


def source_mean(effects, drug, target, backgrounds):
    vectors = [effects[(drug, b)] for b in backgrounds if b != target and (drug, b) in effects]
    return np.mean(vectors, axis=0) if vectors else None


def fit_models(effects, train_drugs, target, backgrounds, n_genes, rank, alpha):
    pairs = [(source_mean(effects, d, target, backgrounds), effects[(d, target)])
             for d in train_drugs if (d, target) in effects and source_mean(effects, d, target, backgrounds) is not None]
    if len(pairs) < 3:
        return None
    X = np.stack([p[0] for p in pairs]); Y = np.stack([p[1] for p in pairs])
    mean = Y.mean(axis=0)
    denom = np.sum(X * X)
    scale = float(np.sum(X * Y) / denom) if denom > 0 else 0.0
    ridge = Ridge(alpha=alpha).fit(X, Y)
    # Low-rank completion uses only training drug effects. Missing training
    # context vectors are replaced by context means before factorization.
    blocks = []
    for b in backgrounds:
        observed = [effects[(d, b)] for d in train_drugs if (d, b) in effects]
        blocks.append(np.mean(observed, axis=0) if observed else np.zeros(n_genes))
    M = np.stack([np.concatenate([effects.get((d, b), blocks[i]) for i, b in enumerate(backgrounds)])
                  for d in train_drugs])
    center = M.mean(axis=0)
    k = min(rank, M.shape[0] - 1, M.shape[1] - 1)
    svd = TruncatedSVD(n_components=k, random_state=0).fit(M - center)
    return dict(mean=mean, scale=scale, ridge=ridge, center=center, basis=svd.components_,
                train_count=len(pairs))


def completion_predict(effects, drug, target, backgrounds, n_genes, model):
    ids = [i for i, b in enumerate(backgrounds) if b != target and (drug, b) in effects]
    if not ids:
        return None
    cols = np.concatenate([np.arange(i * n_genes, (i + 1) * n_genes) for i in ids])
    observed = np.concatenate([effects[(drug, backgrounds[i])] for i in ids])
    basis = model["basis"]
    scores = np.linalg.lstsq(basis[:, cols].T, observed - model["center"][cols], rcond=None)[0]
    j = backgrounds.index(target)
    target_cols = slice(j * n_genes, (j + 1) * n_genes)
    return model["center"][target_cols] + scores @ basis[:, target_cols]


def evaluate(effects, drugs, split_name, backgrounds, genes, models):
    rows = []
    n_genes = len(genes)
    for target in backgrounds:
        model = models[target]
        if model is None:
            continue
        for drug in drugs:
            y = effects.get((drug, target))
            x = source_mean(effects, drug, target, backgrounds)
            if y is None or x is None:
                continue
            predictions = {
                "zero_response": np.zeros(n_genes),
                "target_mean": model["mean"],
                "source_average": x,
                "source_scaling": model["scale"] * x,
                "low_rank_completion": completion_predict(effects, drug, target, backgrounds, n_genes, model),
                "ridge_transfer": model["ridge"].predict(x[None, :])[0],
            }
            for name, pred in predictions.items():
                rows.append(dict(split=split_name, drug=drug, background=target, model=name,
                                 mse=float(np.mean((pred - y) ** 2)),
                                 sign_accuracy=float(np.mean(np.sign(pred) == np.sign(y))),
                                 n_genes=n_genes, n_sources=sum((drug, b) in effects for b in backgrounds if b != target),
                                 n_target_train=model["train_count"]))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--effects", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--ridge-alpha", type=float, default=1.0)
    args = p.parse_args()
    effects, drugs, backgrounds, genes = load_effects(args.effects)
    split = split_drugs(drugs, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    config = dict(input=str(args.effects.resolve()), seed=args.seed, rank=args.rank,
                  ridge_alpha=args.ridge_alpha, n_genes=len(genes), backgrounds=backgrounds)
    (args.out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (args.out / "split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")
    models = {b: fit_models(effects, split["train"], b, backgrounds, len(genes), args.rank, args.ridge_alpha)
              for b in backgrounds}
    results = pd.concat([evaluate(effects, split[s], s, backgrounds, genes, models) for s in ("dev", "test")],
                        ignore_index=True)
    if results.empty:
        raise ValueError("No evaluable held-out drug/background pairs")
    results.to_csv(args.out / "predictions_metrics.csv", index=False)
    summary = results.groupby(["split", "model"], as_index=False).agg(
        mse_mean=("mse", "mean"), mse_median=("mse", "median"),
        sign_accuracy_mean=("sign_accuracy", "mean"), n_pairs=("mse", "size"))
    summary.to_csv(args.out / "baseline_summary.csv", index=False)
    by_background = results.groupby(["split", "background", "model"], as_index=False).agg(
        mse_mean=("mse", "mean"), n_drugs=("drug", "nunique"))
    by_background.to_csv(args.out / "background_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
