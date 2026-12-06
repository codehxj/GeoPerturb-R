"""Post-hoc diagnostics for already frozen ILD1/ILD2 predictions. No model selection."""
from pathlib import Path
import json,sys,h5py,numpy as np,pandas as pd
here=Path(__file__).resolve().parent;root=here.parent
sys.path.insert(0,str(here))
from frozen_round2 import build,predict
from benchmark import load_effects,source_mean
data_path=root/'data/processed/geoperturb_r/stage5_effects.npz'
z=np.load(data_path)
effects,drugs,bgs,genes=load_effects(data_path)
reps={(d,b):z['replicate_effects'][i,j].astype(float) for i,d in enumerate(drugs) for j,b in enumerate(bgs) if (d,b) in effects}
split=json.loads((root/'results/geoperturb_r/selection/split.json').read_text())
models={(b,g):build(effects,reps,split['train'],bgs,b,0,1.,g,'ridge') for b in bgs for g in (False,True)}
def source_agreement(vectors):
 if len(vectors)<2:return np.nan
 c=[]
 for i in range(len(vectors)):
  for j in range(i):
   a,b=vectors[i],vectors[j];c.append(float(np.dot(a,b)/(np.linalg.norm(a)*np.linalg.norm(b)+1e-12)))
 return float(np.mean(c))
def diagnostics(arm,d,dose,b,x,y,plate_disagree,agreement,seen):
 out=[];G=len(y);anchor=models[(b,True)][0]*x;e=y-anchor
 for guided in (False,True):
  pred=predict(models[(b,guided)],x,.5);c=pred-anchor
  ee=float(e@e);cc=float(c@c);ec=float(e@c)
  t=max(0,ec/cc) if cc>0 else 0.
  oracle=max(ec,0)**2/cc/G if cc>0 else 0.
  actual=(2*ec-cc)/G
  out.append(dict(arm=arm,drug=d,dose_uM=dose,background=b,guided=guided,seen_in_ild1=seen,
   n_genes=G,source_norm=float(np.linalg.norm(x)),effect_mse=float(y@y/G),
   residual_norm=float(np.sqrt(ee)),correction_norm=float(np.sqrt(cc)),
   residual_mse=ee/G,correction_mse=cc/G,inner_product=ec,inner_product_per_gene=ec/G,
   cosine=float(ec/(np.sqrt(ee*cc)+1e-12)),optimal_nonnegative_multiplier=t,
   directional_potential=oracle,amplitude_loss=oracle-actual,gain=actual,
   source_agreement=agreement,plate_disagreement=plate_disagree))
 return out
rows=[]
for d in split['test']:
 for b in bgs:
  if (d,b) not in effects:continue
  x=source_mean(effects,d,b,bgs);y=effects[(d,b)]
  a,c=reps[(d,b)];sources=[effects[(d,s)] for s in bgs if s!=b and (d,s) in effects]
  rows+=diagnostics('ILD1',d,np.nan,b,x,y,float(np.mean((a-c)**2)),source_agreement(sources),True)

# Match the frozen ILD2 selection exactly; read target expression only for attribution.
protocol=json.loads((root/'results/geoperturb_r/ild2/ild2_frozen_protocol.json').read_text())
assert protocol['frozen_before_ild2_expression_access']
path=root/'data/raw/gse306429/GSE306429_combined_pseudobulk.h5ad'
with h5py.File(path) as f:
 o=f['obs']
 def col(k):
  v=o[k]
  if isinstance(v,h5py.Group):
   cats=v['categories'][()];return [cats[int(i)].decode() if int(i)>=0 else '' for i in v['codes'][()]]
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
 for d,dose,b,rep,i,j in selected:measured.setdefault((d,dose,b),[]).append((rep,X[i]-X[j]))
 effects2={key:np.mean([v for _,v in vals],axis=0) for key,vals in measured.items() if len(set(r for r,_ in vals))>=2}
 for (d,dose,b),y in effects2.items():
  src=[v for (dd,ds,bb),v in effects2.items() if dd==d and ds==dose and bb!=b]
  if not src:continue
  vals=[v for _,v in measured[(d,dose,b)]]
  disagreement=float(np.mean((vals[0]-vals[1])**2))
  rows+=diagnostics('ILD2',d,dose,b,np.mean(src,axis=0),y,disagreement,source_agreement(src),d in drugs)
out_path=root/'results/geoperturb_r/recomputed';out_path.mkdir(parents=True,exist_ok=True)
frame=pd.DataFrame(rows);frame.to_csv(out_path/'residual_attribution.csv',index=False)
summary=frame.groupby(['arm','guided','seen_in_ild1'],dropna=False).agg(n=('gain','size'),
 residual_mse=('residual_mse','mean'),correction_mse=('correction_mse','mean'),
 cosine=('cosine','mean'),directional_potential=('directional_potential','mean'),
 amplitude_loss=('amplitude_loss','mean'),gain=('gain','mean'),effect_mse=('effect_mse','mean'),
 source_agreement=('source_agreement','mean'),plate_disagreement=('plate_disagreement','mean'))
summary.to_csv(out_path/'attribution_summary.csv')
frame.groupby(['arm','guided','drug']).gain.agg(['mean','count']).to_csv(out_path/'drug_gain.csv')
frame.groupby(['arm','guided','background']).gain.agg(['mean','count']).to_csv(out_path/'background_gain.csv')
print(summary.to_string())
