"""EXP-B: SciPlex3 paired-target training dose versus query/test dose."""
import numpy as np
import pandas as pd
from handoff_common import *

DEST=OUT/'03_NUMERIC_DATA'/'EXP_B'
rows=[]; selections=[]
ctx,doses,split,idx,V,_=load_sciplex()
tr=np.asarray(V[[idx[d] for d in split['train']]],dtype=np.float64)
dv=np.asarray(V[[idx[d] for d in split['dev']]],dtype=np.float64)
tv=np.asarray(V[[idx[d] for d in split['test']]],dtype=np.float64)
for train_zi,train_dose in enumerate(doses):
    for bi,b in enumerate(ctx):
        sources=[j for j in range(3) if j!=bi]
        X,Y=split_mats(tr[:,train_zi],sources,bi)
        DX,DY=split_mats(dv[:,train_zi],sources,bi)
        sx=[tr[:,train_zi,j] for j in sources]
        sd=[dv[:,train_zi,j] for j in sources]
        for eval_zi,eval_dose in enumerate(doses):
            TX,TY=split_mats(tv[:,eval_zi],sources,bi)
            st=[tv[:,eval_zi,j] for j in sources]
            fit=fit_candidates(X,Y,DX,DY,TX,sx,sd,st)
            _,Q=orthobasis(fit['residual'])
            g=geometry(TY,TX,fit['scale'],fit['correction'],Q)
            base=[dict(dataset='SciPlex3',experiment_id='EXP_B',split_id='original',seed=np.nan,
                       train_drugs=35,drug_id=d,recipient=b,train_dose_nM=train_dose,
                       dose_nM=eval_dose,source_count=2,source_subset_id='|'.join(ctx[j] for j in sources))
                  for d in split['test']]
            preds={'source_scaling':fit['source_scaling'],'direct_ridge':fit['direct_ridge'],
                   'geoperturb_r':fit['geoperturb_r'],'source_ridge_expert':fit['expert']}
            rows.extend(rows_for_predictions(base,TY,preds,g))
            selections.append(dict(recipient=b,train_dose_nM=train_dose,dose_nM=eval_dose,
                source_scale=fit['scale'],direct_alpha=fit['direct_alpha'],
                residual_alpha=fit['residual_alpha'],lam=fit['lam'],
                expert_source=ctx[sources[fit['expert_index']]],expert_alpha=fit['expert_alpha']))
        print('EXP-B',train_dose,b,'complete',flush=True)
df=pd.DataFrame(rows)
base=df[df.method=='source_scaling'][['recipient','train_dose_nM','dose_nM','drug_id','mse']].rename(columns={'mse':'scale_mse'})
df=df.merge(base,on=['recipient','train_dose_nM','dose_nM','drug_id'])
df['gain_vs_scaling']=df.scale_mse-df.mse
save_csv(df,DEST/'by_condition.csv')
save_csv(pd.DataFrame(selections),DEST/'model_selection.csv')
by=df.groupby(['train_dose_nM','dose_nM','recipient','method']).agg(
    mse=('mse','mean'),scale_mse=('scale_mse','mean'),gain=('gain_vs_scaling','mean'),
    n_drugs=('drug_id','nunique'),n_conditions=('mse','size'),coverage=('coverage','mean'),
    utilization=('utilization','mean'),alignment=('alignment','mean')).reset_index()
by['relative_gain']=by.gain/by.scale_mse
save_csv(by,DEST/'by_dose_recipient.csv')
save_csv(df.groupby(['train_dose_nM','dose_nM','drug_id','method']).agg(mse=('mse','mean'),
    gain=('gain_vs_scaling','mean')).reset_index(),DEST/'by_drug.csv')
print(by.to_string(index=False))
