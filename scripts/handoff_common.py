"""Shared loaders and exact dual-Ridge utilities for final numeric handoff."""
from __future__ import annotations
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(os.environ['GEOPERTURB_PROJECT_ROOT']).resolve() if os.environ.get('GEOPERTURB_PROJECT_ROOT') else Path(__file__).resolve().parents[3]
OLD=ROOT/'research_extensions'/'geoperturb_finish_2026_11'
OUT=Path(os.environ['GEOPERTURB_OUTPUT_ROOT']).resolve() if os.environ.get('GEOPERTURB_OUTPUT_ROOT') else ROOT/'research_extensions'/'GEOPERTURB_FINAL_DATA_HANDOFF_2026_11_19'
SEEDS=(13,42,2026,3407,20261119)
ALPHAS=(.01,.1,1.,10.)
LAMBDAS=(.25,.5,1.)

def load_tahoe():
    p=OLD/'tahoe_external'
    lock=json.loads((p/'subset_lock.json').read_text())
    rows=pd.read_csv(p/'locked_rows.csv')
    z=np.load(p/'selected_delta_p.npy',mmap_mode='r')
    lookup={(r.drug,r.context):i for i,r in rows.iterrows()}
    contexts=lock['contexts'];split=lock['split']
    v={d:np.stack([np.asarray(z[lookup[d,b]],dtype=np.float64) for b in contexts]) for d in sum(split.values(),[])}
    return contexts,split,v

def load_sciplex():
    p=OLD/'systematic_extension'/'sciplex3'
    lock=json.loads((p/'subset_lock.json').read_text())
    v=np.load(p/'responses.npy',mmap_mode='r')
    reps=np.load(p/'repeat_responses.npy',mmap_mode='r')
    names=sum(lock['split'].values(),[])
    return ('A549','K562','MCF7'),(100.,1000.,10000.),lock['split'],{d:i for i,d in enumerate(names)},v,reps

def ridge(X,Y,alpha):
    return np.linalg.solve(X@X.T+alpha*np.eye(len(X)),Y)

def split_mats(v,source_indices,target_index):
    return v[:,source_indices,:].mean(axis=1),v[:,target_index,:]

def fit_scale(X,Y):
    den=np.sum(X*X)
    return float(np.sum(X*Y)/den) if den>1e-15 else 0.

def fit_candidates(X,Y,DX,DY,TX,source_train=None,source_dev=None,source_test=None):
    """Fit information-matched scaling/direct/residual and optional source expert."""
    s=fit_scale(X,Y); R=Y-s*X
    dg=DX@X.T;tg=TX@X.T
    best_d=best_r=best_e=None
    for a in ALPHAS:
        dcoef=ridge(X,Y,a); dp=dg@dcoef
        ds=float(np.mean((DY-dp)**2))
        if best_d is None or (ds,a)<best_d[:2]:best_d=(ds,a,tg@dcoef)
        rcoef=ridge(X,R,a);dc=dg@rcoef;tc=tg@rcoef
        for lam in LAMBDAS:
            rs=float(np.mean((DY-s*DX-lam*dc)**2))
            if best_r is None or (rs,a,lam)<best_r[:3]:best_r=(rs,a,lam,tc*lam,dc*lam)
        if source_train is not None:
            for j,(sx,sd,st) in enumerate(zip(source_train,source_dev,source_test)):
                ec=ridge(sx,Y,a);ed=(sd@sx.T)@ec
                es=float(np.mean((DY-ed)**2))
                if best_e is None or (es,a,j)<best_e[:3]:best_e=(es,a,j,(st@sx.T)@ec)
    return dict(scale=s,residual=R,source_scaling=s*TX,direct_ridge=best_d[2],
                geoperturb_r=s*TX+best_r[3],correction=best_r[3],
                direct_alpha=best_d[1],residual_alpha=best_r[1],lam=best_r[2],
                expert=best_e[3] if best_e else None,expert_alpha=best_e[1] if best_e else None,
                expert_index=best_e[2] if best_e else None)

def orthobasis(R):
    _,sing,vt=np.linalg.svd(R,full_matrices=False)
    keep=sing>max(R.shape)*np.finfo(float).eps*sing[0]
    return sing[keep],vt[keep]

def geometry(Y,X,s,c,Q):
    E=Y-s*X; PE=(E@Q.T)@Q
    total=np.mean(E*E,axis=1);inside=np.mean(PE*PE,axis=1)
    gain=(2*np.sum(E*c,axis=1)-np.sum(c*c,axis=1))/E.shape[1]
    within=np.mean((PE-c)**2,axis=1)
    cos=np.sum(PE*c,axis=1)/np.maximum(np.linalg.norm(PE,axis=1)*np.linalg.norm(c,axis=1),1e-15)
    ratio=np.linalg.norm(c,axis=1)/np.maximum(np.linalg.norm(PE,axis=1),1e-15)
    return dict(residual_energy=total,in_space_energy=inside,gain=gain,within_error=within,
                coverage=inside/np.maximum(total,1e-15),utilization=gain/np.maximum(inside,1e-15),
                relative_gain=gain/np.maximum(total,1e-15),alignment=cos,magnitude_ratio=ratio)

def rows_for_predictions(base,Y,preds,g=None):
    n=len(Y); G=Y.shape[1]
    out=[]
    for name,p in preds.items():
        err=np.mean((Y-p)**2,axis=1)
        cos=np.sum(Y*p,axis=1)/np.maximum(np.linalg.norm(Y,axis=1)*np.linalg.norm(p,axis=1),1e-15)
        for i in range(n):
            r=dict(base[i],method=name,mse=float(err[i]),response_cosine=float(cos[i]))
            if g is not None and name=='geoperturb_r':
                r.update({k:float(v[i]) for k,v in g.items()})
            out.append(r)
    return out

def save_csv(df,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(path,index=False,float_format='%.17g')
