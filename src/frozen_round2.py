"""Baseline-anchored transfer, with drug-disjoint model selection."""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from benchmark import load_effects, source_mean

_basis_cache = {}

def basis(a, k):
    # Sample-space eigendecomposition avoids a 13k by 13k covariance matrix.
    gram = a @ a.T
    val, vec = np.linalg.eigh(gram)
    order = np.argsort(val)[::-1][:k]
    return (vec[:, order].T @ a) / np.sqrt(np.maximum(val[order], 1e-12))[:, None]

def build(effects, reps, drugs, backgrounds, target, rank, alpha, guided, kind):
    pairs = [(d, source_mean(effects, d, target, backgrounds), effects[(d,target)])
             for d in drugs if (d,target) in effects and source_mean(effects,d,target,backgrounds) is not None]
    X = np.stack([p[1] for p in pairs]); Y = np.stack([p[2] for p in pairs])
    scale = float((X*Y).sum() / max((X*X).sum(), 1e-12))
    R = Y-scale*X
    weights = np.ones(len(pairs))
    if guided:
        disagreement = np.array([np.mean((reps[(d,target)][0]-reps[(d,target)][1])**2)
                                 for d,_,_ in pairs])
        floor = np.median(disagreement)
        weights = 1 / np.maximum(disagreement, floor)
        weights /= weights.mean()
    if kind == 'lowrank':
        cache_key=(tuple(drugs),target,rank,guided)
        if cache_key not in _basis_cache:
            _basis_cache[cache_key]=basis(R*np.sqrt(weights[:,None]), min(rank,len(R)))
        D = _basis_cache[cache_key]
        response = R@D.T
        features = X@D.T
    else:
        D = None
        response = R
        features = X
    # Dual ridge, row weighted; no target held-out response enters fitting.
    A = features*np.sqrt(weights[:,None]); B = response*np.sqrt(weights[:,None])
    coefficient = np.linalg.solve(A@A.T + alpha*np.eye(len(A)), B)
    return scale,D,A,coefficient,weights,R,X,Y

def predict(model, x, lam):
    scale,D,A,coef,*_ = model
    z = x@D.T if D is not None else x
    residual = (z@A.T)@coef
    if D is not None: residual = residual@D
    return scale*x + lam*residual

def main():
    project=ROOT.parent
    data_path=project/'data/processed/geoperturb_r/stage5_effects.npz'
    out_path=project/'results/geoperturb_r/recomputed'
    out_path.mkdir(parents=True,exist_ok=True)
    z=np.load(data_path)
    effects,drugs,backgrounds,genes=load_effects(data_path)
    reps={(d,b): z['replicate_effects'][i,j].astype(float) for i,d in enumerate(drugs)
          for j,b in enumerate(backgrounds) if (d,b) in effects}
    split=json.loads((project/'results/geoperturb_r/selection/split.json').read_text())
    rng=np.random.default_rng(42)
    folds=np.array_split(rng.permutation(split['train']),3)
    configs=[(kind,k,alpha,guided,lam) for kind in ('ridge','lowrank')
             for k in ([0] if kind=='ridge' else [4,8,16,32])
             for alpha in (0.1,1.,10.) for guided in (False,True)
             for lam in (0.,0.5,1.)]
    rows=[]
    for section in ('cv','dev'):
        partitions=[(list(np.concatenate([f for j,f in enumerate(folds) if j!=i])),list(folds[i]))
                    for i in range(3)] if section=='cv' else [(split['train'],split['dev'])]
        for train,valid in partitions:
            for b in backgrounds:
                fit={}
                for kind,k,alpha,guided,lam in configs:
                    key=(kind,k,alpha,guided)
                    if key not in fit: fit[key]=build(effects,reps,train,backgrounds,b,k,alpha,guided,kind)
                    model=fit[key]
                    for d in valid:
                        x=source_mean(effects,d,b,backgrounds)
                        if x is None or (d,b) not in effects: continue
                        y=effects[(d,b)]
                        mse=float(np.mean((predict(model,x,lam)-y)**2))
                        rows.append((section,d,b,kind,k,alpha,guided,lam,mse))
        print(section,'done',flush=True)
    columns=['split','drug','background','kind','k','alpha','guided','lambda','mse']
    scores=pd.DataFrame(rows,columns=columns)
    scores.to_csv(out_path/'selection_scores.csv',index=False)
    summary=scores.groupby(['split','kind','k','alpha','guided','lambda'],as_index=False).mse.mean()
    cv=summary[summary.split=='cv']; dev=summary[summary.split=='dev']
    merged=cv.merge(dev,on=['kind','k','alpha','guided','lambda'],suffixes=('_cv','_dev'))
    merged['selection_score']=(merged.mse_cv+merged.mse_dev)/2
    merged.to_csv(out_path/'selection_summary.csv',index=False)
    chosen=merged.loc[merged.groupby(['kind','guided']).selection_score.idxmin()]
    chosen.to_csv(out_path/'locked_models.csv',index=False)
    out=[]; diagnostics=[]
    for _,row in chosen.iterrows():
        for b in backgrounds:
            m=build(effects,reps,split['train'],backgrounds,b,int(row['k']),float(row['alpha']),bool(row['guided']),row['kind'])
            scale,D,A,coef,w,R,X,Y=m
            diagnostics.append(dict(kind=row['kind'],guided=row['guided'],background=b,scale=scale,
              residual_mse=float(np.mean(R**2)),residual_reconstruction_mse=float(np.mean((R-(R@D.T)@D)**2)) if D is not None else 0,
              source_norm=float(np.mean(np.linalg.norm(X,axis=1))),target_norm=float(np.mean(np.linalg.norm(Y,axis=1))),
              reliability_min=float(w.min()),reliability_max=float(w.max())))
            for section in ('dev','test'):
                for d in split[section]:
                    x=source_mean(effects,d,b,backgrounds)
                    if x is None or (d,b) not in effects: continue
                    y=effects[(d,b)]
                    p=predict(m,x,float(row['lambda']))
                    out.append(dict(split=section,drug=d,background=b,model=f'residual_{row["kind"]}_{"guided" if row["guided"] else "plain"}',
                       mse=float(np.mean((p-y)**2)),effect_strength=float(np.mean(y*y)),prediction_norm=float(np.linalg.norm(p))))
    pd.DataFrame(out).to_csv(out_path/'residual_metrics.csv',index=False)
    pd.DataFrame(diagnostics).to_csv(out_path/'diagnostics.csv',index=False)
    print(chosen.to_string(index=False))

if __name__=='__main__': main()
