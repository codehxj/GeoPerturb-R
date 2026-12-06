"""EXP-F: training-defined gene panels and per-direction residual spectra."""
import json
import sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from handoff_common import *

DEST=OUT/'03_NUMERIC_DATA'/'EXP_F'
DEST.mkdir(parents=True,exist_ok=True)
gene_rows=[];gene_ids=[];spec_rows=[];vector_map=[]

def correlation(a,b):
    aa=a-a.mean();bb=b-b.mean()
    den=np.linalg.norm(aa)*np.linalg.norm(bb)
    return float(aa@bb/den) if den>1e-15 else np.nan

def spectrum(dataset,recipient,drug_ids,dose_values,R,E,C,G):
    sing,Q=orthobasis(R)
    ep=E@Q.T;cp=C@Q.T
    cumulative=np.cumsum(sing*sing)/np.sum(sing*sing)
    for i,(d,dose) in enumerate(zip(drug_ids,dose_values)):
        for j in range(len(sing)):
            a=float(ep[i,j]);b=float(cp[i,j])
            spec_rows.append(dict(dataset=dataset,experiment_id='EXP_F',recipient=recipient,
                drug_id=d,dose_nM=dose,component=j+1,numerical_rank=len(sing),
                singular_value=float(sing[j]),cumulative_train_energy=float(cumulative[j]),
                target_projection_energy=a*a/G,correction_projection_energy=b*b/G,
                marginal_gain=(2*a*b-b*b)/G,component_error=(a-b)**2/G,
                target_coefficient=a,correction_coefficient=b,status='retrospective'))

# SciPlex3 gene panels and residual spectrum.
ctx,doses,split,idx,V,_=load_sciplex()
genes=(OLD/'systematic_extension'/'sciplex3'/'genes.txt').read_text().splitlines()
tr=np.asarray(V[[idx[d] for d in split['train']]],dtype=np.float64).reshape(-1,3,V.shape[-1])
dv=np.asarray(V[[idx[d] for d in split['dev']]],dtype=np.float64).reshape(-1,3,V.shape[-1])
tv=np.asarray(V[[idx[d] for d in split['test']]],dtype=np.float64).reshape(-1,3,V.shape[-1])
all_pred={m:[] for m in ('source_scaling','direct_ridge','geoperturb_r','source_ridge_expert')}
all_true=[];all_source=[]
for bi,b in enumerate(ctx):
    src=[j for j in range(3) if j!=bi]
    X,Y=split_mats(tr,src,bi);DX,DY=split_mats(dv,src,bi);TX,TY=split_mats(tv,src,bi)
    sx=[tr[:,j] for j in src];sd=[dv[:,j] for j in src];st=[tv[:,j] for j in src]
    fit=fit_candidates(X,Y,DX,DY,TX,sx,sd,st)
    preds={'source_scaling':fit['source_scaling'],'direct_ridge':fit['direct_ridge'],
           'geoperturb_r':fit['geoperturb_r'],'source_ridge_expert':fit['expert']}
    for m,p in preds.items():all_pred[m].append(p.astype(np.float32))
    all_true.append(TY.astype(np.float32));all_source.append(TX.astype(np.float32))
    strength=np.mean(np.abs(Y),axis=0)
    order=np.argsort(-strength,kind='stable')
    for rank,j in enumerate(order[:1000],1):
        gene_ids.append(dict(dataset='SciPlex3',recipient=b,gene_rank=rank,gene_id=genes[j],
                             gene_index=int(j),train_mean_absolute_effect=float(strength[j])))
    drugids=[d for d in split['test'] for _ in doses]
    dosevals=list(doses)*len(split['test'])
    for k in (50,100,250,500,1000):
        ix=order[:k]
        for m,p in preds.items():
            for i,(drug,dose) in enumerate(zip(drugids,dosevals)):
                y=TY[i,ix];z=p[i,ix]
                gene_rows.append(dict(dataset='SciPlex3',experiment_id='EXP_F',split_id='original',
                    drug_id=drug,recipient=b,dose_nM=dose,method=m,top_k=k,n_genes=k,
                    mse=float(np.mean((y-z)**2)),pearson=correlation(y,z),
                    spearman=correlation(rankdata(y),rankdata(z)),
                    cosine=float(y@z/max(np.linalg.norm(y)*np.linalg.norm(z),1e-15)),
                    sign_agreement=float(np.mean(np.sign(y)==np.sign(z)))))
    spectrum('SciPlex3',b,drugids,dosevals,fit['residual'],TY-fit['scale']*TX,fit['correction'],TY.shape[1])
    print('EXP-F SciPlex3',b,'complete',flush=True)

save_csv(pd.DataFrame(gene_rows),DEST/'gene_panel_by_condition.csv')
save_csv(pd.DataFrame(gene_ids),DEST/'training_gene_rank.csv')
np.save(DEST/'sciplex_test_target.npy',np.stack(all_true))
np.save(DEST/'sciplex_test_source.npy',np.stack(all_source))
for m,arr in all_pred.items():np.save(DEST/f'sciplex_pred_{m}.npy',np.stack(arr))
save_csv(pd.DataFrame([dict(recipient=b,drug_id=d,dose_nM=dose,row_in_recipient=i)
    for b in ctx for i,(d,dose) in enumerate((d,z) for d in split['test'] for z in doses)]),DEST/'prediction_array_index.csv')

# Tahoe full-panel spectra, using the exact locked split and original selection grid.
ctx,split,V=load_tahoe()
for bi,b in enumerate(ctx):
    tr=np.stack([V[d] for d in split['train']]);dv=np.stack([V[d] for d in split['dev']]);tv=np.stack([V[d] for d in split['test']])
    X=np.delete(tr,bi,axis=1).mean(axis=1);Y=tr[:,bi]
    DX=np.delete(dv,bi,axis=1).mean(axis=1);DY=dv[:,bi]
    TX=np.delete(tv,bi,axis=1).mean(axis=1);TY=tv[:,bi]
    fit=fit_candidates(X,Y,DX,DY,TX)
    spectrum('Tahoe',b,split['test'],[500.]*45,fit['residual'],TY-fit['scale']*TX,fit['correction'],TY.shape[1])
    print('EXP-F Tahoe',b,'complete',flush=True)

# ILD1 frozen weighted operator spectra.
sys.path.insert(0,str(ROOT/'src'/'geoperturb_r'))
from benchmark import load_effects,source_mean
from frozen_round2 import build,predict
npz=np.load(ROOT/'data'/'processed'/'geoperturb_r'/'stage5_effects.npz')
effects,drugs,bgs,_=load_effects(ROOT/'data'/'processed'/'geoperturb_r'/'stage5_effects.npz')
reps={(d,b):npz['replicate_effects'][i,j].astype(float) for i,d in enumerate(drugs)
      for j,b in enumerate(bgs) if (d,b) in effects}
split=json.loads((ROOT/'results'/'geoperturb_r'/'selection'/'split.json').read_text())
for b in bgs:
    model=build(effects,reps,split['train'],bgs,b,0,1.,True,'ridge')
    names=[];xx=[];yy=[]
    for d in split['test']:
        if (d,b) not in effects:continue
        x=source_mean(effects,d,b,bgs)
        if x is None:continue
        names.append(d);xx.append(x);yy.append(effects[d,b])
    X=np.stack(xx);Y=np.stack(yy);s=model[0]
    C=np.stack([predict(model,x,.5)-s*x for x in X])
    spectrum('ILD1',b,names,[np.nan]*len(names),model[5],Y-s*X,C,Y.shape[1])
    print('EXP-F ILD1',b,'complete',flush=True)
sp=pd.DataFrame(spec_rows)
save_csv(sp,DEST/'spectrum_by_component_condition.csv')
sumsp=sp.groupby(['dataset','recipient','component']).agg(singular_value=('singular_value','first'),
    cumulative_train_energy=('cumulative_train_energy','first'),target_projection_energy=('target_projection_energy','mean'),
    correction_projection_energy=('correction_projection_energy','mean'),marginal_gain=('marginal_gain','mean'),
    component_error=('component_error','mean'),n_conditions=('drug_id','size')).reset_index()
save_csv(sumsp,DEST/'spectrum_by_component.csv')
gm=pd.DataFrame(gene_rows)
save_csv(gm.groupby(['recipient','dose_nM','method','top_k']).agg(mse=('mse','mean'),pearson=('pearson','mean'),
    spearman=('spearman','mean'),cosine=('cosine','mean'),sign_agreement=('sign_agreement','mean'),
    n_conditions=('drug_id','size')).reset_index(),DEST/'gene_panel_summary.csv')
print('EXP-F',len(gm),'gene-panel rows',len(sp),'spectrum rows',flush=True)
