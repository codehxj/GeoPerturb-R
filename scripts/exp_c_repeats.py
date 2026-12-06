"""EXP-C: all 3x3 measured-source/target repeat-effect combinations."""
import numpy as np
import pandas as pd
from handoff_common import *

DEST=OUT/'03_NUMERIC_DATA'/'EXP_C'
ctx,doses,split,idx,V,rep=load_sciplex()
tr=np.asarray(V[[idx[d] for d in split['train']]],dtype=np.float64).reshape(-1,3,V.shape[-1])
dv=np.asarray(V[[idx[d] for d in split['dev']]],dtype=np.float64).reshape(-1,3,V.shape[-1])
test_idx=[idx[d] for d in split['test']]
tv=np.asarray(V[test_idx],dtype=np.float64).reshape(-1,3,V.shape[-1])
rv=np.asarray(rep[test_idx],dtype=np.float64).reshape(-1,3,2,V.shape[-1])
units=pd.read_csv(OLD/'systematic_extension'/'sciplex3'/'experimental_units.csv')
units=units[units.split=='test']
units['control_id']=units.cell+'|'+units.plate+'|'+units.replicate
all_units=pd.read_csv(OLD/'systematic_extension'/'sciplex3'/'experimental_units.csv')
all_units['control_id']=all_units.cell+'|'+all_units.plate+'|'+all_units.replicate
reuse=all_units.groupby('control_id').size().to_dict()
unit={(r.drug,r.dose_nM,r.cell,r.replicate):r for r in units.itertuples()}
rows=[];choices=[]
for bi,b in enumerate(ctx):
    src=[j for j in range(3) if j!=bi]
    X,Y=split_mats(tr,src,bi);DX,DY=split_mats(dv,src,bi);TX,TY=split_mats(tv,src,bi)
    source_tr=[tr[:,j] for j in src];source_dev=[dv[:,j] for j in src];source_te=[tv[:,j] for j in src]
    fit=fit_candidates(X,Y,DX,DY,TX,source_tr,source_dev,source_te)
    da,ra,lam=fit['direct_alpha'],fit['residual_alpha'],fit['lam']
    D=ridge(X,Y,da);R=Y-fit['scale']*X;C=ridge(X,R,ra)
    ej=fit['expert_index']; EX=source_tr[ej]
    E=ridge(EX,Y,fit['expert_alpha'])
    _,Q=orthobasis(R)
    choices.append(dict(recipient=b,source_scale=fit['scale'],direct_alpha=da,
                        residual_alpha=ra,lam=lam,expert_source=ctx[src[ej]],expert_alpha=fit['expert_alpha']))
    for sm in ('mean','rep1','rep2'):
        if sm=='mean': source=tv[:,src].mean(axis=1)
        else: source=rv[:,src,int(sm[-1])-1,:].mean(axis=1)
        if sm=='mean': expert_src=tv[:,src[ej]]
        else: expert_src=rv[:,src[ej],int(sm[-1])-1]
        correction=lam*((source@X.T)@C)
        preds={'source_scaling':fit['scale']*source,
               'direct_ridge':(source@X.T)@D,
               'geoperturb_r':fit['scale']*source+correction,
               'source_ridge_expert':(expert_src@EX.T)@E}
        for tm in ('mean','rep1','rep2'):
            target=tv[:,bi] if tm=='mean' else rv[:,bi,int(tm[-1])-1]
            g=geometry(target,source,fit['scale'],correction,Q)
            base=[]
            for i,(drug,zi) in enumerate((d,z) for d in split['test'] for z in range(3)):
                dose=doses[zi]
                target_reps=[unit[drug,dose,b,r] for r in ('rep1','rep2')]
                source_reps=[unit[drug,dose,ctx[sj],r] for sj in src for r in ('rep1','rep2')]
                tcos=float(rv[i,bi,0]@rv[i,bi,1]/max(np.linalg.norm(rv[i,bi,0])*np.linalg.norm(rv[i,bi,1]),1e-15))
                sr1=rv[i,src,0].mean(axis=0);sr2=rv[i,src,1].mean(axis=0)
                scos=float(sr1@sr2/max(np.linalg.norm(sr1)*np.linalg.norm(sr2),1e-15))
                selected_t=target_reps if tm=='mean' else [target_reps[int(tm[-1])-1]]
                selected_s=source_reps if sm=='mean' else [r for r in source_reps if r.replicate==sm]
                base.append(dict(dataset='SciPlex3',experiment_id='EXP_C',split_id='original',seed=np.nan,
                    train_drugs=35,drug_id=drug,recipient=b,dose_nM=dose,source_mode=sm,target_mode=tm,
                    source_count=2,source_subset_id='|'.join(ctx[j] for j in src),
                    source_plate_ids='|'.join(r.plate for r in selected_s),source_well_ids='|'.join(r.well for r in selected_s),
                    target_plate_ids='|'.join(r.plate for r in selected_t),target_well_ids='|'.join(r.well for r in selected_t),
                    source_control_ids='|'.join(r.control_id for r in selected_s),
                    target_control_ids='|'.join(r.control_id for r in selected_t),
                    control_reuse_count=max(reuse[r.control_id] for r in selected_s+selected_t),
                    target_repeat_cosine=tcos,source_repeat_cosine=scos,
                    independent_treatment_plates=True))
            rows.extend(rows_for_predictions(base,target,preds,g))
    print('EXP-C',b,'complete',flush=True)
df=pd.DataFrame(rows)
base=df[df.method=='source_scaling'][['recipient','dose_nM','drug_id','source_mode','target_mode','mse']].rename(columns={'mse':'scale_mse'})
df=df.merge(base,on=['recipient','dose_nM','drug_id','source_mode','target_mode'])
df['gain_vs_scaling']=df.scale_mse-df.mse
save_csv(df,DEST/'by_condition.csv')
save_csv(pd.DataFrame(choices),DEST/'frozen_model_selection.csv')
summary=df.groupby(['source_mode','target_mode','method']).agg(mse=('mse','mean'),scale_mse=('scale_mse','mean'),
    gain=('gain_vs_scaling','mean'),target_repeat_cosine=('target_repeat_cosine','mean'),
    source_repeat_cosine=('source_repeat_cosine','mean'),control_reuse_count=('control_reuse_count','mean'),
    n_conditions=('mse','size'),n_drugs=('drug_id','nunique')).reset_index()
summary['relative_gain']=summary.gain/summary.scale_mse
save_csv(summary,DEST/'by_repeat_mode.csv')
save_csv(df.groupby(['recipient','source_mode','target_mode','method']).agg(mse=('mse','mean'),
    gain=('gain_vs_scaling','mean')).reset_index(),DEST/'by_recipient.csv')
old=pd.read_csv(OLD/'systematic_extension'/'sciplex3'/'condition_scores.csv')
for m in ('source_scaling','direct_ridge','geoperturb_r','source_ridge_expert'):
    x=df[(df.source_mode=='mean')&(df.target_mode=='mean')&(df.method==m)].mse.mean()
    y=old[old.model==m].mse.mean()
    assert abs(x-y)<1e-10,(m,x,y)
print(summary.to_string(index=False))
