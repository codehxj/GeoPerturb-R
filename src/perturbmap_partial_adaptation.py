"""Independent partial PerturbMap-GR adaptation; target-mean base replaces unavailable gene descriptors."""
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
here=Path(__file__).resolve().parent;root=here.parent
sys.path.insert(0,str(here))
from frozen_round2 import basis
from benchmark import load_effects
effects,drugs,bgs,genes=load_effects(root/'data/processed/geoperturb_r/stage5_effects.npz')
split=json.loads((root/'results/geoperturb_r/selection/split.json').read_text())
train,dev,test=[split[k] for k in ('train','dev','test')]
Y=np.stack([effects[(d,b)] for d in train for b in bgs if (d,b) in effects])
mu=Y.mean(axis=0);U=basis(Y-mu,16)
def coord(y):return (y-mu)@U.T
def decode(z):return mu+z@U
rows=[];routes=[]
for target in bgs:
 ty=np.stack([effects[(d,target)] for d in train if (d,target) in effects])
 base=decode(coord(ty.mean(axis=0)))
 experts={}; calibration={}
 for source in bgs:
  if source==target:continue
  paired=[d for d in train if (d,source) in effects and (d,target) in effects]
  xs=np.stack([coord(effects[(d,source)]) for d in paired]); ys=np.stack([coord(effects[(d,target)]) for d in paired])
  xm=xs.mean(axis=0);ym=ys.mean(axis=0);xc=xs-xm;yc=ys-ym
  eta=float(np.mean(np.sum(xc*xc,axis=1)))
  A=np.linalg.solve(xc.T@xc+eta*np.eye(16),xc.T@yc)
  def expert(d,s=source,xm=xm,ym=ym,A=A):return decode(ym+(coord(effects[(d,s)])-xm)@A)
  experts[source]=expert
  valid=[d for d in dev if (d,source) in effects and (d,target) in effects]
  if not valid:continue
  true=np.stack([effects[(d,target)] for d in valid]);proposal=np.stack([expert(d) for d in valid]);direction=proposal-base
  alpha=float(np.clip(np.sum((true-base)*direction)/max(np.sum(direction**2),1e-12),0,1))
  calibrated=base+alpha*direction
  rho=max(0,1-float(np.mean((calibrated-true)**2))/max(float(np.mean((base-true)**2)),1e-12))
  calibration[source]=(alpha,rho,len(valid))
  routes.append(dict(target=target,source=source,alpha=alpha,rho=rho,n_dev=len(valid)))
 for section,ids in [('dev',dev),('test',test)]:
  for d in ids:
   if (d,target) not in effects:continue
   available=[s for s in bgs if s in calibration and (d,s) in effects and calibration[s][1]>0]
   if available:
    weight=np.array([calibration[s][1]*calibration[s][2] for s in available]);weight/=weight.sum()
    pred=sum(w*(base+calibration[s][0]*(experts[s](d)-base)) for w,s in zip(weight,available))
   else:pred=base
   rows.append(dict(split=section,drug=d,background=target,model='perturbmap_gr_partial_adaptation',mse=float(np.mean((pred-effects[(d,target)])**2)),n_routes=len(available)))
out_path=root/'results/geoperturb_r/recomputed';out_path.mkdir(parents=True,exist_ok=True)
pd.DataFrame(routes).to_csv(out_path/'perturbmap_routes.csv',index=False)
pd.DataFrame(rows).to_csv(out_path/'perturbmap_adaptation_metrics.csv',index=False)
print(pd.DataFrame(rows).groupby('split').mse.agg(['mean','count']))
