"""EXP-D: five fixed SciPlex3 drug splits plus original, nested paired budgets."""
import numpy as np
import pandas as pd
from handoff_common import *

DEST=OUT/'03_NUMERIC_DATA'/'EXP_D'
ctx,doses,_,idx,V,_=load_sciplex()
lock=pd.read_csv(OUT/'06_REPRODUCIBILITY'/'SPLITS_AND_SEEDS.csv')
rows=[];choices=[]
for sid,g in lock.groupby('split_id',sort=False):
    train=g[g.role=='train'].sort_values('train_rank').drug_id.tolist()
    dev=g[g.role=='dev'].drug_id.tolist()
    test=g[g.role=='test'].drug_id.tolist()
    assert len(train)==35 and len(dev)==20 and len(test)==45
    seed=g.seed.dropna().iloc[0] if g.seed.notna().any() else np.nan
    dvar=np.asarray(V[[idx[d] for d in dev]],dtype=np.float64).reshape(-1,3,V.shape[-1])
    tvar=np.asarray(V[[idx[d] for d in test]],dtype=np.float64).reshape(-1,3,V.shape[-1])
    for budget in (5,10,20,35):
        tr=np.asarray(V[[idx[d] for d in train[:budget]]],dtype=np.float64).reshape(-1,3,V.shape[-1])
        for bi,b in enumerate(ctx):
            source=[j for j in range(3) if j!=bi]
            X,Y=split_mats(tr,source,bi);DX,DY=split_mats(dvar,source,bi);TX,TY=split_mats(tvar,source,bi)
            fit=fit_candidates(X,Y,DX,DY,TX)
            _,Q=orthobasis(fit['residual'])
            geo=geometry(TY,TX,fit['scale'],fit['correction'],Q)
            base=[dict(dataset='SciPlex3',experiment_id='EXP_D',split_id=sid,seed=seed,
                       train_drugs=budget,drug_id=d,recipient=b,dose_nM=doses[zi],
                       source_count=2,source_subset_id='|'.join(ctx[j] for j in source))
                  for d in test for zi in range(3)]
            preds={'source_scaling':fit['source_scaling'],'direct_ridge':fit['direct_ridge'],
                   'geoperturb_r':fit['geoperturb_r']}
            rows.extend(rows_for_predictions(base,TY,preds,geo))
            choices.append(dict(split_id=sid,seed=seed,train_drugs=budget,recipient=b,
                                source_scale=fit['scale'],direct_alpha=fit['direct_alpha'],
                                residual_alpha=fit['residual_alpha'],lam=fit['lam']))
        print('EXP-D',sid,budget,'complete',flush=True)
df=pd.DataFrame(rows)
base=df[df.method=='source_scaling'][['split_id','train_drugs','drug_id','recipient','dose_nM','mse']].rename(columns={'mse':'scale_mse'})
df=df.merge(base,on=['split_id','train_drugs','drug_id','recipient','dose_nM'])
df['gain_vs_scaling']=df.scale_mse-df.mse
save_csv(df,DEST/'by_condition.csv')
save_csv(pd.DataFrame(choices),DEST/'model_selection.csv')
by=df.groupby(['split_id','seed','train_drugs','recipient','method'],dropna=False).agg(
    mse=('mse','mean'),scale_mse=('scale_mse','mean'),gain=('gain_vs_scaling','mean'),
    n_drugs=('drug_id','nunique'),n_conditions=('mse','size')).reset_index()
by['relative_gain']=by.gain/by.scale_mse
save_csv(by,DEST/'by_recipient.csv')
drug=df.groupby(['split_id','seed','train_drugs','drug_id','method'],dropna=False).agg(
    mse=('mse','mean'),gain=('gain_vs_scaling','mean')).reset_index()
save_csv(drug,DEST/'by_drug.csv')
overall=df.groupby(['split_id','seed','train_drugs','method'],dropna=False).agg(
    mse=('mse','mean'),scale_mse=('scale_mse','mean'),gain=('gain_vs_scaling','mean'),
    condition_wins=('gain_vs_scaling',lambda x:int((x>0).sum())),n_conditions=('mse','size')).reset_index()
overall['relative_gain']=overall.gain/overall.scale_mse
save_csv(overall,DEST/'by_split_budget.csv')
old=pd.read_csv(OLD/'systematic_extension'/'sciplex3'/'method_summary.csv').set_index('model')
orig=overall[(overall.split_id=='original')&(overall.train_drugs==35)].set_index('method')
for m in ('source_scaling','direct_ridge','geoperturb_r'):
    assert abs(orig.loc[m,'mse']-old.loc[m,'mse'])<1e-10
print(overall.to_string(index=False))
