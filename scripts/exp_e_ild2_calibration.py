"""EXP-E: fixed-fold ILD2 amplitude calibration learning curve."""
import json
import sys
import numpy as np
import pandas as pd
from handoff_common import *

DEST=OUT/'03_NUMERIC_DATA'/'EXP_E'
e5=pd.read_csv(OLD/'e5_condition_decomposition.csv')
unseen=e5[(e5.arm=='ILD2')&(~e5.seen_in_ild1)].copy()
protocol=json.loads((OLD/'e4_protocol.json').read_text())
folds=protocol['folds'];names=sorted(unseen.drug.unique())
assert len(names)==23 and len(unseen)==168

sys.path.insert(0,str(ROOT/'src'/'geoperturb_r'))
from benchmark import load_effects
from frozen_round2 import build
npz=np.load(ROOT/'data'/'processed'/'geoperturb_r'/'stage5_effects.npz')
effects,drugs,bgs,_=load_effects(ROOT/'data'/'processed'/'geoperturb_r'/'stage5_effects.npz')
reps={(d,b):npz['replicate_effects'][i,j].astype(float) for i,d in enumerate(drugs)
      for j,b in enumerate(bgs) if (d,b) in effects}
split=json.loads((ROOT/'results'/'geoperturb_r'/'selection'/'split.json').read_text())
scales={b:build(effects,reps,split['train'],bgs,b,0,1.,True,'ridge')[0] for b in bgs}

records=[];fitrows=[]
for seed in SEEDS:
    for fold,held in enumerate(folds):
        pool=sorted(set(names)-set(held))
        order=list(np.random.default_rng(seed+fold).permutation(pool))
        held_df=unseen[unseen.drug.isin(held)]
        for budget in (0,1,2,4,8,12):
            chosen=order[:budget]
            calibr=unseen[unseen.drug.isin(chosen)]
            if budget:
                dd=calibr.groupby('drug')[['ec','cc']].mean()
                num=float(dd.ec.mean());den=float(dd.cc.mean())
                gamma=float(np.clip(num/den,0,1)) if den>1e-12 else 0.
            else:num=den=np.nan;gamma=1.
            refit={}
            for b in bgs:
                by=calibr[calibr.background==b].groupby('drug')[['xx','xy']].mean()
                s=float(by.xy.mean()/by.xx.mean()) if len(by) and by.xx.mean()>1e-12 else float(scales[b])
                refit[b]=s
            fitrows.append(dict(seed=seed,fold=fold,calibration_budget=budget,
                calibration_drugs='|'.join(chosen),gamma=gamma,numerator=num,denominator=den,
                **{f'scale_{b}':v for b,v in refit.items()}))
            for r in held_df.itertuples():
                refit_mse=float(r.yy-2*refit[r.background]*r.xy+refit[r.background]**2*r.xx)
                calibrated=float(r.source_mse-2*gamma*r.ec+gamma*gamma*r.cc)
                base=dict(dataset='GSE306429_ILD2',experiment_id='EXP_E',split_id=f'fold_{fold}',
                          seed=seed,calibration_budget=budget,fold=fold,drug_id=r.drug,
                          recipient=r.background,dose_uM=r.dose_uM,gamma=gamma,n_calibration_drugs=budget)
                for method,mse in [('source_scaling',r.source_mse),('frozen',r.frozen_mse),
                                   ('amplitude_calibration',calibrated),('refit_source_scaling',refit_mse)]:
                    records.append(dict(base,method=method,mse=float(mse),
                        gain_vs_scaling=float(r.source_mse-mse)))
    print('EXP-E',seed,'complete',flush=True)
df=pd.DataFrame(records)
save_csv(df,DEST/'by_condition.csv')
save_csv(pd.DataFrame(fitrows),DEST/'calibration_fits.csv')
drug=df.groupby(['seed','calibration_budget','drug_id','method']).agg(mse=('mse','mean'),
    gain=('gain_vs_scaling','mean'),n_conditions=('mse','size')).reset_index()
save_csv(drug,DEST/'by_drug.csv')
summary=[];bootstrap=[]
for (seed,budget,method),g in drug.groupby(['seed','calibration_budget','method']):
    baseline=drug[(drug.seed==seed)&(drug.calibration_budget==budget)&(drug.method=='source_scaling')].set_index('drug_id').mse
    vals=g.set_index('drug_id').loc[baseline.index]
    delta=(baseline-vals.mse).to_numpy()
    rng=np.random.default_rng(int(seed+100*budget+sum(ord(c) for c in method)))
    draw=delta[rng.integers(0,len(delta),size=(10000,len(delta)))].mean(axis=1)
    row=dict(seed=seed,calibration_budget=budget,method=method,n_drugs=len(delta),
             mse=float(vals.mse.mean()),scale_mse=float(baseline.mean()),gain=float(delta.mean()),
             relative_gain=float(delta.mean()/baseline.mean()),benefiting_drugs=int((delta>0).sum()),
             negative_transfer_drugs=int((delta<0).sum()),
             ci_low=float(np.quantile(draw,.025)),ci_high=float(np.quantile(draw,.975)))
    summary.append(row)
save_csv(pd.DataFrame(summary),DEST/'by_seed_budget.csv')
history=pd.read_csv(OLD/'e4_drug_scores.csv')
hist=df[(df.seed==20261119)&df.calibration_budget.isin([4,8])]
new=hist.pivot_table(index=['calibration_budget','drug_id'],columns='method',values='mse',aggfunc='mean')
for r in history.itertuples():
    old={'source_scaling':r.source_scaling,'frozen':r.frozen,'amplitude_calibration':r.few_shot_gamma,
         'refit_source_scaling':r.refit_scaling}
    for m,x in old.items():assert abs(new.loc[(r.budget,r.drug),m]-x)<1e-10,(r.budget,r.drug,m)
print(pd.DataFrame(summary).to_string(index=False))
