"""Metadata-locked SciPlex3 source-observed transfer experiment.

Uses distinct treatment wells and plate/replicate-matched vehicle controls.
The panel, genes, and split are fixed without reading expression values.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = HERE / "systematic_extension" / "sciplex3"
OUT.mkdir(parents=True, exist_ok=True)
RAW = ROOT / "data/raw/external_geometry/SrivatsanTrapnell2020_sciplex3.h5ad"
META = ROOT / "results/state_geometry/embeddings/sciplex3/cell_metadata.csv.gz"
VOCAB = ROOT / "results/poc_state_v2/genes.txt"
CELLS = ("A549", "K562", "MCF7")
DOSES = (100., 1000., 10000.)
REPS = ("rep1", "rep2")
SEED = 20261119
NT = 32
NC = 64
ALPHAS = (.01, .1, 1., 10.)
LAMBDAS = (.25, .5, 1.)


def hseed(value):
    return int.from_bytes(hashlib.sha256(repr((SEED, value)).encode()).digest()[:8], "little")


def choose(rows, n, key):
    return np.sort(np.random.default_rng(hseed(key)).choice(np.asarray(rows, dtype=np.int64), n, replace=False))


def prepare():
    if (OUT / "responses.npy").exists():
        return
    md = pd.read_csv(META, low_memory=False)
    md = md[md.encodable.astype(bool) & (md.time == 24)].copy()
    treated = md[(~md.is_control) & md.dose_value.isin(DOSES)]
    counts = treated.groupby(["perturbation", "dose_value", "cell_line", "replicate"]).size()
    controls = md[md.is_control]
    control_lookup = {k: g.source_row.to_numpy(np.int64) for k, g in controls.groupby(["cell_line", "plate", "replicate"])}
    eligible = []
    for drug in sorted(treated.perturbation.dropna().unique()):
        if not all(counts.get((drug, dose, cell, rep), 0) >= NT for dose in DOSES for cell in CELLS for rep in REPS):
            continue
        units = treated[treated.perturbation == drug]
        good = True
        for (dose, cell, rep), group in units.groupby(["dose_value", "cell_line", "replicate"]):
            if dose not in DOSES or cell not in CELLS or rep not in REPS:
                continue
            if group.plate.nunique() != 1 or group.well.nunique() != 1:
                good = False
                break
            if len(control_lookup.get((cell, group.plate.iloc[0], rep), [])) < NC:
                good = False
                break
        if good:
            eligible.append(drug)
    ordered = sorted(eligible, key=lambda d: hashlib.sha256(("sciplex3-v1|" + d).encode()).hexdigest())
    if len(ordered) < 100:
        raise RuntimeError(f"Only {len(ordered)} eligible drugs, need 100")
    drugs = ordered[:100]
    split = {"train": drugs[:35], "dev": drugs[35:55], "test": drugs[55:]}
    with h5py.File(RAW, "r") as f:
        gene_names = f["var/gene_symbol"].asstr()[:]
        wanted = set(x.strip() for x in VOCAB.read_text().splitlines() if x.strip())
        first = {}
        for i, name in enumerate(gene_names):
            if name in wanted and name not in first:
                first[name] = i
        indices = np.array(sorted(first.values()), dtype=np.int64)
        if len(indices) < 10000:
            raise RuntimeError(f"Only {len(indices)} mapped genes")
        (OUT / "genes.txt").write_text("\n".join(gene_names[indices]) + "\n")
        indptr = f["X/indptr"][:]
        data_ds = f["X/data"]
        index_ds = f["X/indices"]
        index_map = np.full(len(gene_names), -1, dtype=np.int32)
        index_map[indices] = np.arange(len(indices), dtype=np.int32)
        groups = {}
        design = []
        for drug in drugs:
            sub = treated[treated.perturbation == drug]
            for dose in DOSES:
                for cell in CELLS:
                    for rep in REPS:
                        g = sub[(sub.dose_value == dose) & (sub.cell_line == cell) & (sub.replicate == rep)]
                        plate, well = g.plate.iloc[0], g.well.iloc[0]
                        tk = ("treated", drug, dose, cell, rep)
                        ck = ("control", cell, plate, rep)
                        groups[tk] = choose(g.source_row, NT, tk)
                        if ck not in groups:
                            groups[ck] = choose(control_lookup[(cell, plate, rep)], NC, ck)
                        design.append(dict(drug=drug, dose_nM=dose, cell=cell, replicate=rep, plate=plate,
                                           well=well, treated_cells_available=len(g), control_cells_available=len(control_lookup[(cell, plate, rep)]),
                                           split=next(s for s, names in split.items() if drug in names)))
        rowgroups = {}
        for key, arr in groups.items():
            for row in arr:
                if int(row) in rowgroups:
                    raise RuntimeError("Overlapping sampled cell rows")
                rowgroups[int(row)] = key
        sums = {k: np.zeros(len(indices), dtype=np.float64) for k in groups}
        ns = {k: 0 for k in groups}
        for j, row in enumerate(sorted(rowgroups)):
            a, b = int(indptr[row]), int(indptr[row+1])
            ix = index_ds[a:b]
            raw = data_ds[a:b]
            lib = float(raw.sum())
            if lib <= 0:
                continue
            mapped = index_map[ix]
            mask = mapped >= 0
            vals = np.log1p(10000 * raw[mask].astype(np.float64) / lib)
            key = rowgroups[row]
            sums[key][mapped[mask]] += vals
            ns[key] += 1
            if j and j % 10000 == 0:
                print(f"SciPlex cells {j}/{len(rowgroups)}", flush=True)
        effect = np.empty((len(drugs), len(DOSES), len(CELLS), len(indices)), dtype=np.float32)
        repeat = np.empty((len(drugs), len(DOSES), len(CELLS), len(REPS), len(indices)), dtype=np.float32)
        for di, drug in enumerate(drugs):
            for zi, dose in enumerate(DOSES):
                for ci, cell in enumerate(CELLS):
                    sub = [r for r in design if r["drug"] == drug and r["dose_nM"] == dose and r["cell"] == cell]
                    for ri, rec in enumerate(sub):
                        tk = ("treated", drug, dose, cell, rec["replicate"])
                        ck = ("control", cell, rec["plate"], rec["replicate"])
                        repeat[di, zi, ci, ri] = sums[tk] / ns[tk] - sums[ck] / ns[ck]
                    effect[di, zi, ci] = repeat[di, zi, ci].mean(axis=0)
        np.save(OUT / "responses.npy", effect)
        np.save(OUT / "repeat_responses.npy", repeat)
        pd.DataFrame(design).to_csv(OUT / "experimental_units.csv", index=False)
        lock = dict(source=str(RAW.relative_to(ROOT)), gene_rule="unique gene symbols matching pre-existing poc_state_v2 vocabulary, in source axis order",
                    effect="mean of two treatment-well effects, each log1p(CP10K) minus cell/plate/replicate-matched vehicle control",
                    treatment_cell_cap=NT, control_cell_cap=NC, dose_nM=DOSES, time_h=24,
                    selection="first 100 SHA256(sciplex3-v1|drug) among metadata-eligible drugs", eligible_drugs=len(eligible), split=split,
                    gene_count=len(indices), treatment_wells=len(design), sampled_cells=len(rowgroups))
        (OUT / "subset_lock.json").write_text(json.dumps(lock, indent=2))


def ridge(x, y, a):
    return np.linalg.solve(x @ x.T + a * np.eye(len(x)), y)


def run():
    prepare()
    lock = json.loads((OUT / "subset_lock.json").read_text())
    split = lock["split"]
    drugs = sum(split.values(), [])
    idx = {d:i for i,d in enumerate(drugs)}
    v = np.load(OUT / "responses.npy", mmap_mode="r").astype(np.float64)
    rep = np.load(OUT / "repeat_responses.npy", mmap_mode="r")
    G = v.shape[-1]
    scores, geom, choices, rank_scores, rank_geom = [], [], [], [], []
    for ci, cell in enumerate(CELLS):
        tv = v[[idx[d] for d in split["train"]]]
        x = np.delete(tv, ci, axis=2).mean(axis=2).reshape(-1, G)
        y = tv[:,:,ci].reshape(-1, G)
        scale = float(np.sum(x*y) / np.sum(x*x))
        residual = y - scale*x
        _, singular, vt = np.linalg.svd(residual, full_matrices=False)
        rank = int(np.sum(singular > max(residual.shape)*np.finfo(float).eps*singular[0]))
        q = vt[:rank]
        strong = np.argsort(-np.mean(np.abs(y), axis=0), kind="stable")[:250]
        sets = {}
        for part in ("dev", "test"):
            w = v[[idx[d] for d in split[part]]]
            sets[part] = (w, np.delete(w, ci, axis=2).mean(axis=2).reshape(-1,G), w[:,:,ci].reshape(-1,G))
        dv, dx, dy = sets["dev"]
        w, tx, ty = sets["test"]
        dgram, tgram = dx @ x.T, tx @ x.T
        best_d, best_r, best_e = None, None, None
        best_rank = {}
        for a in ALPHAS:
            dcoef = ridge(x,y,a)
            dp = dgram @ dcoef
            dscore = float(np.mean((dy-dp)**2))
            if best_d is None or (dscore,a)<best_d[:2]:
                best_d = (dscore,a,tgram@dcoef)
            rcoef = ridge(x,residual,a)
            dc, tc = dgram@rcoef, tgram@rcoef
            for lam in LAMBDAS:
                rscore = float(np.mean((dy-scale*dx-lam*dc)**2))
                if best_r is None or (rscore,a,lam)<best_r[:3]:
                    best_r=(rscore,a,lam,tc*lam)
                for label in (1,2,4,8,16,24,"full"):
                    k=rank if label=="full" else int(label)
                    if k>rank: continue
                    qb=q[:k]
                    dc_k=(dc@qb.T)@qb
                    tc_k=(tc@qb.T)@qb
                    ks=float(np.mean((dy-scale*dx-lam*dc_k)**2))
                    old=best_rank.get(str(label))
                    if old is None or (ks,a,lam)<old[:3]:
                        best_rank[str(label)]=(ks,a,lam,tc_k*lam,k)
            for sj, src in enumerate(CELLS):
                if sj==ci: continue
                sx=tv[:,:,sj].reshape(-1,G)
                de=dv[:,:,sj].reshape(-1,G)
                te=w[:,:,sj].reshape(-1,G)
                ecoef=ridge(sx,y,a)
                ep=(de@sx.T)@ecoef
                escore=float(np.mean((dy-ep)**2))
                if best_e is None or (escore,a,sj)<best_e[:3]:
                    best_e=(escore,a,sj,(te@sx.T)@ecoef)
        choices.extend([dict(target=cell,method="direct_ridge",alpha=best_d[1]),
                        dict(target=cell,method="geoperturb_r",alpha=best_r[1],lam=best_r[2]),
                        dict(target=cell,method="source_ridge_expert",alpha=best_e[1],source=CELLS[best_e[2]])])
        corr=best_r[3]
        preds={"source_scaling":scale*tx,"direct_ridge":best_d[2],
               "source_ridge_expert":best_e[3],"geoperturb_r":scale*tx+corr}
        e=ty-scale*tx
        pe=(e@q.T)@q
        for label,(rscore,ra,rl,rc,k) in best_rank.items():
            pred=scale*tx+rc
            rank_scores.append(dict(target=cell,rank_label=label,rank=k,alpha=ra,lam=rl,
                                    test_mse=float(np.mean((ty-pred)**2)),dev_mse=rscore))
        for label in (1,2,4,8,16,24,"full"):
            k=rank if label=="full" else int(label)
            if k>rank: continue
            qb=q[:k]
            pe_k=(e@qb.T)@qb
            pc_k=(corr@qb.T)@qb
            total=float(np.mean(e*e)); inside=float(np.mean(pe_k*pe_k))
            gain=float(np.mean(2*e*pc_k-pc_k*pc_k))
            rank_geom.append(dict(target=cell,rank_label=str(label),rank=k,full_rank=rank,
                coverage=inside/total,utilization=gain/inside,relative_gain=gain/total,
                fixed_prediction_mse=float(np.mean((e-pc_k)**2)),
                within_error=float(np.mean((pe_k-pc_k)**2))))
        for n, drug in enumerate(split["test"]):
            for zi,dose in enumerate(DOSES):
                i=n*len(DOSES)+zi
                for model,p in preds.items():
                    top_y=ty[i,strong]; top_p=p[i,strong]
                    scores.append(dict(drug=drug,dose_nM=dose,target=cell,model=model,mse=float(np.mean((ty[i]-p[i])**2)),
                                       direction_cosine=float(np.dot(ty[i],p[i])/(max(np.linalg.norm(ty[i])*np.linalg.norm(p[i]),1e-15))),
                                       strong_gene_mse=float(np.mean((top_y-top_p)**2)),
                                       strong_gene_direction_cosine=float(top_y@top_p/max(np.linalg.norm(top_y)*np.linalg.norm(top_p),1e-15)),
                                       repeat_cosine=float(np.dot(rep[idx[drug],zi,ci,0],rep[idx[drug],zi,ci,1])/
                                           max(np.linalg.norm(rep[idx[drug],zi,ci,0])*np.linalg.norm(rep[idx[drug],zi,ci,1]),1e-15))))
                total=float(np.mean(e[i]*e[i])); inside=float(np.mean(pe[i]*pe[i])); gain=float((2*e[i]@corr[i]-corr[i]@corr[i])/G)
                geom.append(dict(drug=drug,dose_nM=dose,target=cell,residual_energy=total,in_space_energy=inside,
                    within_error=float(np.mean((pe[i]-corr[i])**2)),gain=gain,
                    direction_cosine=float(pe[i]@corr[i]/max(np.linalg.norm(pe[i])*np.linalg.norm(corr[i]),1e-15)),
                    magnitude_ratio=float(np.linalg.norm(corr[i])/max(np.linalg.norm(pe[i]),1e-15))))
        print(f"SciPlex target={cell} complete",flush=True)
    sc=pd.DataFrame(scores); ge=pd.DataFrame(geom)
    sc.to_csv(OUT/"condition_scores.csv",index=False)
    ge.to_csv(OUT/"geometry_conditions.csv",index=False)
    pd.DataFrame(choices).to_csv(OUT/"dev_selection.csv",index=False)
    pd.DataFrame(rank_scores).to_csv(OUT/"low_rank_prediction.csv",index=False)
    pd.DataFrame(rank_geom).to_csv(OUT/"fixed_rank_geometry.csv",index=False)
    summary=sc.groupby("model").agg(mse=("mse","mean"),conditions=("mse","size"),drugs=("drug","nunique")).reset_index()
    base=float(summary.loc[summary.model=="source_scaling","mse"].iloc[0]);summary["relative_gain"]=(base-summary.mse)/base
    summary.to_csv(OUT/"method_summary.csv",index=False)
    groups=ge.groupby("target")[["residual_energy","in_space_energy","gain","within_error","direction_cosine","magnitude_ratio"]].mean().reset_index()
    groups["coverage"]=groups.in_space_energy/groups.residual_energy
    groups["utilization"]=groups.gain/groups.in_space_energy
    groups["relative_gain"]=groups.gain/groups.residual_energy
    groups.to_csv(OUT/"background_geometry.csv",index=False)
    print(summary.to_string(index=False));print(groups.to_string(index=False))


if __name__=="__main__":
    run()
