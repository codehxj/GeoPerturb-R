"""EXP-A: enumerate source-availability subsets, fixed before test scoring."""
from __future__ import annotations
from itertools import combinations
import numpy as np
import pandas as pd
from handoff_common import *

DEST=OUT/'03_NUMERIC_DATA'/'EXP_A'
records=[]; choices=[]; sublist=[]

def run_dataset(dataset,contexts,split,values,doses):
    drugs=sum(split.values(),[])
    for bi,b in enumerate(contexts):
        avail=[j for j in range(len(contexts)) if j!=bi]
        ks=(1,2,3,5,7) if dataset=='Tahoe' else (1,2)
        for k in ks:
            for combo in combinations(avail,k):
                sources=[contexts[j] for j in combo]
                sid='|'.join(sources)
                sublist.append(dict(dataset=dataset,recipient=b,source_count=k,source_subset_id=sid,
                                    source_names=sid,status='evaluated'))
                def block(section):
                    v=np.stack([values[d] for d in split[section]])
                    if v.ndim==4: v=v.reshape(-1,len(contexts),v.shape[-1])
                    x,y=split_mats(v,combo,bi)
                    return v,x,y
                tr,X,Y=block('train'); dv,DX,DY=block('dev');tv,TX,TY=block('test')
                fit=fit_candidates(X,Y,DX,DY,TX)
                _,Q=orthobasis(fit['residual'])
                g=geometry(TY,TX,fit['scale'],fit['correction'],Q)
                if dataset=='Tahoe':
                    base=[dict(dataset=dataset,experiment_id='EXP_A',split_id='original',seed=np.nan,
                               train_drugs=35,drug_id=d,recipient=b,dose_nM=500.,source_count=k,
                               source_subset_id=sid,source_disagreement=float(np.mean(np.var(tv[i,combo,:],axis=0))))
                          for i,d in enumerate(split['test'])]
                else:
                    base=[dict(dataset=dataset,experiment_id='EXP_A',split_id='original',seed=np.nan,
                               train_drugs=35,drug_id=d,recipient=b,dose_nM=doses[zi],source_count=k,
                               source_subset_id=sid,source_disagreement=float(np.mean(np.var(tv[i,combo,:],axis=0))))
                          for i,(d,zi) in enumerate((d,z) for d in split['test'] for z in range(len(doses)))]
                preds={'source_scaling':fit['source_scaling'],'direct_ridge':fit['direct_ridge'],
                       'geoperturb_r':fit['geoperturb_r']}
                records.extend(rows_for_predictions(base,TY,preds,g))
                choices.append(dict(dataset=dataset,recipient=b,source_subset_id=sid,source_count=k,
                                    source_scale=fit['scale'],direct_alpha=fit['direct_alpha'],
                                    residual_alpha=fit['residual_alpha'],lam=fit['lam']))
            print(dataset,b,'source_count',k,'complete',flush=True)

def main():
    ctx,split,V=load_tahoe();run_dataset('Tahoe',ctx,split,V,(500.,))
    ctx,doses,split,idx,V,_=load_sciplex()
    values={d:np.asarray(V[i],dtype=np.float64) for d,i in idx.items()}
    run_dataset('SciPlex3',ctx,split,values,doses)
    df=pd.DataFrame(records)
    scale=df[df.method=='source_scaling'][['dataset','recipient','drug_id','dose_nM','source_subset_id','mse']].rename(columns={'mse':'scale_mse'})
    df=df.merge(scale,on=['dataset','recipient','drug_id','dose_nM','source_subset_id'])
    df['gain_vs_scaling']=df.scale_mse-df.mse
    save_csv(df,DEST/'by_condition.csv')
    save_csv(pd.DataFrame(choices),DEST/'model_selection.csv')
    save_csv(pd.DataFrame(sublist),DEST/'source_subsets.csv')
    by=df.groupby(['dataset','recipient','source_count','source_subset_id','method']).agg(
        mse=('mse','mean'),scale_mse=('scale_mse','mean'),gain=('gain_vs_scaling','mean'),
        conditions=('mse','size'),drugs=('drug_id','nunique'),source_disagreement=('source_disagreement','mean'),
        coverage=('coverage','mean'),utilization=('utilization','mean')).reset_index()
    by['relative_gain']=by.gain/by.scale_mse
    save_csv(by,DEST/'by_subset.csv')
    count=by.groupby(['dataset','source_count','method']).agg(mean_mse=('mse','mean'),sd_subset_mse=('mse','std'),
        mean_gain=('gain','mean'),mean_relative_gain=('relative_gain','mean'),subsets=('source_subset_id','size')).reset_index()
    save_csv(count,DEST/'by_source_count.csv')
    print(count.to_string(index=False))

if __name__=='__main__':main()
