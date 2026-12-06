"""Drug-disjoint retrospective few-shot ILD2 adaptation and oracle space audit."""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd
import h5py

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src/geoperturb_r'))
from benchmark import load_effects,source_mean
from frozen_round2 import build,predict

SEED=20261119
z=np.load(ROOT/'data/processed/geoperturb_r/stage5_effects.npz')
effects,drugs,bgs,genes=load_effects(ROOT/'data/processed/geoperturb_r/stage5_effects.npz')
reps={(d,b):z['replicate_effects'][i,j].astype(float) for i,d in enumerate(drugs)
      for j,b in enumerate(bgs) if (d,b) in effects}
split=json.loads((ROOT/'results/geoperturb_r/selection/split.json').read_text())
protocol=json.loads((ROOT/'results/geoperturb_r/ild2/ild2_frozen_protocol.json').read_text())
assert protocol['frozen_before_ild2_expression_access']
models={b:build(effects,reps,split['train'],bgs,b,0,1.,True,'ridge') for b in bgs}
spaces={}
for b,m in models.items():
    R=m[5]
    u,s,vh=np.linalg.svd(R,full_matrices=False)
    keep=s>max(R.shape)*np.finfo(float).eps*s[0]
    spaces[b]=vh[keep]

records=[]
def add(arm,d,dose,b,x,y):
    x=np.asarray(x,dtype=np.float64);y=np.asarray(y,dtype=np.float64)
    m=models[b];anchor=m[0]*x;c=predict(m,x,.5)-anchor;e=y-anchor
    Q=spaces[b];pe=(e@Q.T)@Q
    total=float(e@e/len(e));inside=float(pe@pe/len(e))
    outside=float((e-pe)@(e-pe)/len(e))
    within=float((pe-c)@(pe-c)/len(e))
    gain=float((2*e@c-c@c)/len(e))
    assert abs(total-(inside+outside))<1e-8
    assert abs(gain-(inside-within))<1e-8
    records.append(dict(arm=arm,drug=d,dose_uM=dose,background=b,seen_in_ild1=d in drugs,
        residual_energy=total,space_potential=inside,outside_energy=outside,
        within_space_error=within,gain=gain,source_mse=total,
        frozen_mse=float(np.mean((y-anchor-c)**2)),
        ec=float(e@c/len(e)),cc=float(c@c/len(e)),
        xx=float(x@x/len(e)),xy=float(x@y/len(e)),yy=float(y@y/len(e))))

for d in split['test']:
    for b in bgs:
        if (d,b) in effects:
            x=source_mean(effects,d,b,bgs)
            if x is not None:add('ILD1',d,np.nan,b,x,effects[(d,b)])

path=ROOT/'data/raw/gse306429/GSE306429_combined_pseudobulk.h5ad'
with h5py.File(path) as f:
    obs=f['obs']
    def col(k):
        v=obs[k]
        if isinstance(v,h5py.Group):
            cats=v['categories'][()]
            return [cats[int(i)].decode() if int(i)>=0 else '' for i in v['codes'][()]]
        return v[()].tolist()
    meta=pd.DataFrame({k:col(k) for k in ['compound_name','dose_uM','cell_id','plate','replicate','timepoint_hr','library_id']})
    meta['arm']=meta.plate.str.slice(0,4)
    meta=meta[(meta.arm=='ILD2')&(meta.timepoint_hr==24)&meta.cell_id.isin(protocol['backgrounds'])]
    controls=meta[meta.compound_name=='DMSO'].groupby('library_id').apply(lambda x:x.index.tolist()).to_dict()
    selected=[]
    for i,r in meta[meta.compound_name!='DMSO'].iterrows():
        ids=controls.get(r.library_id,[])
        if len(ids)==1:selected.append((r.compound_name,float(r.dose_uM),r.cell_id,str(r.replicate),i,ids[0]))
    X=f['X'][()].astype(np.float32)
    measured={}
    for d,dose,b,rep,i,j in selected:
        measured.setdefault((d,dose,b),[]).append((rep,X[i]-X[j]))
    effects2={key:np.mean([v for _,v in vals],axis=0) for key,vals in measured.items()
              if len(set(rep for rep,_ in vals))>=2}
    for (d,dose,b),y in effects2.items():
        src=[v for (dd,ds,bb),v in effects2.items() if dd==d and ds==dose and bb!=b]
        if src:add('ILD2',d,dose,b,np.mean(src,axis=0),y)

df=pd.DataFrame(records)
df.to_csv(OUT/'e5_condition_decomposition.csv',index=False)
df['group']=np.where(df.arm=='ILD1','ILD1 viewed',np.where(df.seen_in_ild1,'ILD2 ILD1-seen','ILD2 ILD1-unseen'))
df.groupby('group').agg(conditions=('gain','size'),drugs=('drug','nunique'),
    residual_energy=('residual_energy','mean'),space_potential=('space_potential','mean'),
    outside_energy=('outside_energy','mean'),within_space_error=('within_space_error','mean'),
    gain=('gain','mean')).to_csv(OUT/'e5_group_summary.csv')

# E4 uses only the 23 ILD1-unseen ILD2 identities and one fixed seeded five-fold partition.
unseen=df[(df.arm=='ILD2') & (~df.seen_in_ild1)].copy()
names=sorted(unseen.drug.unique())
assert len(names)==23 and len(unseen)==168
folds=np.array_split(np.random.default_rng(SEED).permutation(names),5)
protocol_out={'seed':SEED,'folds':[list(f) for f in folds],
 'budgets':[4,8],'calibration_pool':'ILD2 drugs absent from ILD1 only',
 'gamma_bounds':[0,1],'calibration_weight':'equal drug weight; conditions averaged within drug',
 'scale_baseline':'ILD2 calibration-only recipient-specific least-squares source scale, fallback frozen scale'}
(OUT/'e4_protocol.json').write_text(json.dumps(protocol_out,indent=2))

out=[];cal=[]
for fold,held in enumerate(folds):
    pool=sorted(set(names)-set(held))
    order=list(np.random.default_rng(SEED+fold).permutation(pool))
    for budget in (4,8):
        chosen=order[:budget]
        train=unseen[unseen.drug.isin(chosen)]
        bydrug=train.groupby('drug')[['ec','cc']].mean()
        den=float(bydrug.cc.mean());num=float(bydrug.ec.mean())
        gamma=float(np.clip(num/den,0,1)) if den>1e-12 else 0.
        scales={}
        for b in bgs:
            z=train[train.background==b]
            zdrug=z.groupby('drug')[['xx','xy']].mean()
            den_s=float(zdrug.xx.mean());num_s=float(zdrug.xy.mean())
            scales[b]=num_s/den_s if den_s>1e-12 else models[b][0]
        cal.append(dict(fold=fold,budget=budget,calibration_drugs='|'.join(chosen),gamma=gamma,
                        numerator=num,denominator=den,**{f'scale_{b}':v for b,v in scales.items()}))
        for _,r in unseen[unseen.drug.isin(held)].iterrows():
            frozen_scale=models[r.background][0]
            # ||y - s_new x||^2/G from sufficient statistics; gamma risk from e,c.
            scale_mse=r.yy-2*scales[r.background]*r.xy+scales[r.background]**2*r.xx
            calibrated=r.source_mse-2*gamma*r.ec+gamma**2*r.cc
            out.append(dict(fold=fold,budget=budget,drug=r.drug,dose_uM=r.dose_uM,
                background=r.background,gamma=gamma,source_scaling=r.source_mse,
                frozen=r.frozen_mse,few_shot_gamma=calibrated,
                refit_scaling=scale_mse))
pd.DataFrame(cal).to_csv(OUT/'e4_calibration.csv',index=False)
e4=pd.DataFrame(out)
e4.to_csv(OUT/'e4_condition_scores.csv',index=False)
drug=e4.groupby(['budget','drug'])[['source_scaling','frozen','few_shot_gamma','refit_scaling']].mean().reset_index()
drug.to_csv(OUT/'e4_drug_scores.csv',index=False)
summary=[]
for budget,g in drug.groupby('budget'):
    base=g.source_scaling
    for method in ('source_scaling','frozen','few_shot_gamma','refit_scaling'):
        delta=base-g[method]
        summary.append(dict(budget=budget,method=method,drugs=len(g),drug_mean_mse=float(g[method].mean()),
            drug_mean_gain=float(delta.mean()),relative_gain=float(delta.mean()/base.mean()),
            benefiting_drugs=int((delta>0).sum()),negative_transfer_drugs=int((delta<0).sum())))
pd.DataFrame(summary).to_csv(OUT/'e4_summary.csv',index=False)
print(pd.DataFrame(summary).to_string(index=False))
print((OUT/'e5_group_summary.csv').read_text())
