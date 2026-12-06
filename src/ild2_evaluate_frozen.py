"""Run only after ild2_frozen_protocol.json exists; no ILD2 tuning."""
from pathlib import Path
import json,sys,h5py,numpy as np,pandas as pd
here=Path(__file__).resolve().parent;root=here.parent
assert json.loads((root/'results/geoperturb_r/ild2/ild2_frozen_protocol.json').read_text())['frozen_before_ild2_expression_access']
sys.path.insert(0,str(here))
from frozen_round2 import build,predict
from benchmark import load_effects,source_mean
data_path=root/'data/processed/geoperturb_r/stage5_effects.npz'
effects,drugs,bgs,genes=load_effects(data_path)
z=np.load(data_path)
reps={(d,b):z['replicate_effects'][i,j].astype(float) for i,d in enumerate(drugs) for j,b in enumerate(bgs) if (d,b) in effects}
train=json.loads((root/'results/geoperturb_r/selection/split.json').read_text())['train']
target_bgs=json.loads((root/'results/geoperturb_r/ild2/ild2_frozen_protocol.json').read_text())['backgrounds']
models={b:build(effects,reps,train,bgs,b,0,1.,True,'ridge') for b in target_bgs}
path=root/'data/raw/gse306429/GSE306429_combined_pseudobulk.h5ad'
with h5py.File(path) as f:
 o=f['obs']
 def col(k):
  v=o[k]
  if isinstance(v,h5py.Group):
   c=v['categories'][()];return [c[int(i)].decode() if int(i)>=0 else '' for i in v['codes'][()]]
  return v[()].tolist()
 meta=pd.DataFrame({k:col(k) for k in ['compound_name','dose_uM','cell_id','plate','replicate','timepoint_hr','library_id']})
 meta['arm']=meta.plate.str.slice(0,4)
 meta=meta[(meta.arm=='ILD2')&(meta.timepoint_hr==24)&meta.cell_id.isin(target_bgs)].copy()
 controls=meta[meta.compound_name=='DMSO'].groupby('library_id').apply(lambda x:x.index.tolist()).to_dict()
 rows=[]
 for i,r in meta[meta.compound_name!='DMSO'].iterrows():
  ids=controls.get(r.library_id,[])
  if len(ids)!=1:continue
  rows.append((r.compound_name,float(r.dose_uM),r.cell_id,str(r.replicate),i,ids[0]))
 # Target expression is first opened after protocol was frozen.
 X=f['X'][()].astype(np.float32)
 measured={}
 for d,dose,b,rep,i,j in rows:
  measured.setdefault((d,dose,b),[]).append((rep,X[i]-X[j]))
 effects2={key:np.mean([v for _,v in vals],axis=0) for key,vals in measured.items() if len(set(r for r,_ in vals))>=2}
 out=[]
 for (d,dose,b),y in effects2.items():
  src=[v for (dd,ds,bb),v in effects2.items() if dd==d and ds==dose and bb!=b]
  if not src:continue
  x=np.mean(src,axis=0);m=models[b]
  for name,p in [('zero_response',np.zeros_like(x)),('source_scaling',m[0]*x),('residual_ridge_guided',predict(m,x,.5))]:
   out.append(dict(drug=d,dose_uM=dose,background=b,model=name,mse=float(np.mean((p-y)**2)),effect_strength=float(np.mean(y*y))))
out_path=root/'results/geoperturb_r/recomputed';out_path.mkdir(parents=True,exist_ok=True)
pd.DataFrame(out).to_csv(out_path/'ild2_metrics.csv',index=False)
print(pd.DataFrame(out).groupby('model').mse.agg(['mean','count']))
