"""One fixed Tahoe validation: information-matched baselines and residual geometry."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent/'tahoe_external'
lock=json.loads((OUT/'subset_lock.json').read_text())
rows=pd.read_csv(OUT/'locked_rows.csv')
Z=np.load(OUT/'selected_delta_p.npy',mmap_mode='r')
assert Z.shape==(800,18151) and np.isfinite(Z).all()
contexts=lock['contexts'];split=lock['split'];G=Z.shape[1]
row={(r.drug,r.context):i for i,r in rows.iterrows()}
V={d:np.stack([np.asarray(Z[row[d,b]],dtype=np.float64) for b in contexts]) for d in sum(split.values(),[])}
alphas=(.01,.1,1.,10.)
lambdas=(.25,.5,1.)

def ridge(X,Y,alpha):
    # Prediction as x X^T (XX^T + alpha I)^-1 Y, no intercept.
    return np.linalg.solve(X@X.T+alpha*np.eye(len(X)),Y)

def summarize_score(y,p):
    return np.mean((y-p)**2,axis=1)

all_scores=[];geometry=[];selection=[]
for bi,b in enumerate(contexts):
    train=np.stack([V[d] for d in split['train']])
    X=np.mean(np.delete(train,bi,axis=1),axis=1);Y=train[:,bi,:]
    s=float((X*Y).sum()/(X*X).sum())
    R=Y-s*X
    U,S,VT=np.linalg.svd(R,full_matrices=False)
    keep=S>max(R.shape)*np.finfo(float).eps*S[0]
    Q=VT[keep]
    data={}
    for section in ('dev','test'):
        v=np.stack([V[d] for d in split[section]])
        sx=np.mean(np.delete(v,bi,axis=1),axis=1)
        data[section]=dict(v=v,x=sx,y=v[:,bi,:],drugs=split[section])
    # Source anchor; same fixed input budget for all models.
    for section,z in data.items():
        preds={'zero_response':np.zeros_like(z['y']),'source_average':z['x'],
               'source_scaling':s*z['x']}
        for name,p in preds.items():
            for d,mse in zip(z['drugs'],summarize_score(z['y'],p)):
                all_scores.append(dict(split=section,drug=d,target=b,model=name,mse=float(mse)))
    # Direct Ridge and prior-centred residual Ridge; select globally per recipient on dev.
    dev=data['dev']
    candidates=[]
    for alpha in alphas:
        D=ridge(X,Y,alpha);C=ridge(X,R,alpha)
        pdirect=(dev['x']@X.T)@D
        f=(dev['x']@X.T)@C
        candidates.append(('direct_ridge',alpha,1.,float(np.mean((dev['y']-pdirect)**2))))
        for lam in lambdas:
            p=s*dev['x']+lam*f
            candidates.append(('geoperturb_r_unweighted',alpha,lam,float(np.mean((dev['y']-p)**2))))
    chosen={}
    for method in ('direct_ridge','geoperturb_r_unweighted'):
        chosen[method]=min((x for x in candidates if x[0]==method),key=lambda x:(x[3],x[1],x[2]))
        selection.append(dict(target=b,model=method,alpha=chosen[method][1],lam=chosen[method][2],dev_mse=chosen[method][3]))
    # Recipient-specific source-to-target Ridge expert, one observed source at inference.
    expert_candidates=[]
    for sj,src in enumerate(contexts):
        if sj==bi:continue
        XS=train[:,sj,:]
        for alpha in alphas:
            E=ridge(XS,Y,alpha)
            pred=(dev['v'][:,sj,:]@XS.T)@E
            expert_candidates.append((sj,alpha,float(np.mean((dev['y']-pred)**2))))
    sj,expert_alpha,expert_dev=min(expert_candidates,key=lambda x:(x[2],x[0],x[1]))
    selection.append(dict(target=b,model='source_ridge_expert',source=contexts[sj],alpha=expert_alpha,lam=1.,dev_mse=expert_dev))
    D=ridge(X,Y,chosen['direct_ridge'][1]);C=ridge(X,R,chosen['geoperturb_r_unweighted'][1])
    E=ridge(train[:,sj,:],Y,expert_alpha)
    lam=chosen['geoperturb_r_unweighted'][2]
    for section,z in data.items():
        direct=(z['x']@X.T)@D
        corr=lam*((z['x']@X.T)@C)
        pred=s*z['x']+corr
        expert=(z['v'][:,sj,:]@train[:,sj,:].T)@E
        for name,p in [('direct_ridge',direct),('geoperturb_r_unweighted',pred),
                       ('prior_centered_ridge_same_prediction',pred),('source_ridge_expert',expert)]:
            for d,mse in zip(z['drugs'],summarize_score(z['y'],p)):
                all_scores.append(dict(split=section,drug=d,target=b,model=name,mse=float(mse)))
        if section!='test':continue
        for i,d in enumerate(z['drugs']):
            e=z['y'][i]-s*z['x'][i];c=corr[i]
            for k in (1,2,4,8,16,len(Q)):
                q=Q[:k];pe=(e@q.T)@q;pc=(c@q.T)@q
                energy=float(e@e/G);inside=float(pe@pe/G)
                gain=float((2*e@pc-pc@pc)/G)
                within=float(np.mean((pe-pc)**2))
                geometry.append(dict(drug=d,target=b,rank=k,full_rank=len(Q),
                    coverage=inside/energy if energy>0 else np.nan,
                    utilization=gain/inside if inside>0 else np.nan,
                    relative_gain=gain/energy if energy>0 else np.nan,
                    residual_energy=energy,space_potential=inside,
                    outside_energy=energy-inside,within_space_error=within,
                    actual_gain=gain,full_correction_mse=float(np.mean((e-c)**2)),
                    truncated_correction_mse=float(np.mean((e-pc)**2))))
                assert abs(gain-(inside-within))<1e-8
    print('target',b,'complete',flush=True)

scores=pd.DataFrame(all_scores);scores.to_csv(OUT/'condition_scores.csv',index=False)
pd.DataFrame(selection).to_csv(OUT/'dev_selection.csv',index=False)
geom=pd.DataFrame(geometry);geom.to_csv(OUT/'geometry_rank_conditions.csv',index=False)
test=scores[scores.split=='test']
summary=test.groupby('model').agg(mean_mse=('mse','mean'),conditions=('mse','size'),drugs=('drug','nunique')).reset_index()
base=test[test.model=='source_scaling'][['drug','target','mse']].rename(columns={'mse':'scale_mse'})
paired=test.merge(base,on=['drug','target'])
paired['gain']=paired.scale_mse-paired.mse
extras=paired.groupby('model').agg(condition_win_fraction=('gain',lambda v:float((v>0).mean())))
drug=paired.groupby(['model','drug'])[['gain','mse']].mean().reset_index()
drug_stats=drug.groupby('model').agg(drug_mean_gain=('gain','mean'),drug_win_fraction=('gain',lambda v:float((v>0).mean())))
summary=summary.join(extras,on='model').join(drug_stats,on='model')
summary.to_csv(OUT/'test_summary.csv',index=False)
geom[geom['rank']==geom.full_rank].groupby('target').agg(coverage=('space_potential','mean'),
    total=('residual_energy','mean'),gain=('actual_gain','mean'),within=('within_space_error','mean')).to_csv(OUT/'geometry_background_raw.csv')
print(summary.to_string(index=False))
