"""EXP-G train-defined source strength and retrospective noise; EXP-H annotations."""
import numpy as np
import pandas as pd
from handoff_common import *

GDEST=OUT/'03_NUMERIC_DATA'/'EXP_G';HDEST=OUT/'03_NUMERIC_DATA'/'EXP_H'
rows=[]
ctx,split,V=load_tahoe()
scores=pd.read_csv(OLD/'tahoe_external'/'condition_scores.csv')
for bi,b in enumerate(ctx):
    def norm(d):
        x=np.delete(V[d],bi,axis=0).mean(axis=0)
        return float(np.sqrt(np.mean(x*x)))
    cut=np.quantile([norm(d) for d in split['train']],[.25,.5,.75])
    for d in split['test']:
        s=norm(d);q=int(np.searchsorted(cut,s,side='right')+1)
        sub=scores[(scores.split=='test')&(scores.drug==d)&(scores.target==b)]
        for r in sub.itertuples():
            if r.model not in ('source_scaling','direct_ridge','geoperturb_r_unweighted'):continue
            rows.append(dict(dataset='Tahoe',experiment_id='EXP_G',drug_id=d,recipient=b,dose_nM=500.,
                source_strength=s,source_strength_q=q,q25=cut[0],q50=cut[1],q75=cut[2],
                method='geoperturb_r' if r.model=='geoperturb_r_unweighted' else r.model,mse=r.mse,
                stratum_definition='training_source_strength'))
ctx,doses,split,idx,V,rep=load_sciplex()
scores=pd.read_csv(OLD/'systematic_extension'/'sciplex3'/'condition_scores.csv')
for bi,b in enumerate(ctx):
    src=[j for j in range(3) if j!=bi]
    train=np.asarray(V[[idx[d] for d in split['train']]])
    train_src=np.mean(train[:,:,src,:],axis=2)
    cut=np.quantile(np.sqrt(np.mean(train_src*train_src,axis=-1)).ravel(),[.25,.5,.75])
    for d in split['test']:
        for zi,dose in enumerate(doses):
            x=np.asarray(V[idx[d],zi,src]).mean(axis=0)
            s=float(np.sqrt(np.mean(x*x)))
            q=int(np.searchsorted(cut,s,side='right')+1)
            a=np.asarray(rep[idx[d],zi,bi,0]);c=np.asarray(rep[idx[d],zi,bi,1])
            disagree=float(np.mean((a-c)**2))
            for r in scores[(scores.drug==d)&(scores.dose_nM==dose)&(scores.target==b)].itertuples():
                rows.append(dict(dataset='SciPlex3',experiment_id='EXP_G',drug_id=d,recipient=b,dose_nM=dose,
                    source_strength=s,source_strength_q=q,q25=cut[0],q50=cut[1],q75=cut[2],
                    method=r.model,mse=r.mse,repeat_disagreement=disagree,
                    stratum_definition='training_source_strength'))
df=pd.DataFrame(rows)
base=df[df.method=='source_scaling'][['dataset','drug_id','recipient','dose_nM','mse']].rename(columns={'mse':'scale_mse'})
df=df.merge(base,on=['dataset','drug_id','recipient','dose_nM'])
df['gain_vs_scaling']=df.scale_mse-df.mse
save_csv(df,GDEST/'by_condition.csv')
sumg=df.groupby(['dataset','source_strength_q','method']).agg(mse=('mse','mean'),
    scale_mse=('scale_mse','mean'),gain=('gain_vs_scaling','mean'),
    n_conditions=('mse','size'),n_drugs=('drug_id','nunique')).reset_index()
sumg['relative_gain']=sumg.gain/sumg.scale_mse
save_csv(sumg,GDEST/'by_source_strength.csv')
sc=df[df.dataset=='SciPlex3'].copy()
sc['repeat_disagreement_q']=pd.qcut(sc.repeat_disagreement,4,labels=[1,2,3,4],duplicates='drop')
noise=sc.groupby(['repeat_disagreement_q','method'],observed=True).agg(mse=('mse','mean'),
    gain=('gain_vs_scaling','mean'),n_conditions=('mse','size')).reset_index()
noise['stratum_definition']='retrospective_target_repeat_disagreement'
save_csv(noise,GDEST/'by_repeat_noise_retrospective.csv')

annot=pd.read_csv(OLD/'systematic_extension'/'sciplex3'/'condition_scores_annotated.csv')
wide=annot.pivot_table(index=['drug','dose_nM','target','pathway_level_1'],columns='model',values='mse').reset_index()
wide['gain_vs_scaling']=wide.source_scaling-wide.geoperturb_r
save_csv(wide,HDEST/'by_condition.csv')
drug=wide.groupby(['pathway_level_1','drug']).agg(source_mse=('source_scaling','mean'),
    geoperturb_mse=('geoperturb_r','mean'),gain=('gain_vs_scaling','mean'),
    n_conditions=('gain_vs_scaling','size')).reset_index()
drug['relative_gain']=drug.gain/drug.source_mse
save_csv(drug,HDEST/'by_drug_class.csv')
summ=wide.groupby('pathway_level_1').agg(source_mse=('source_scaling','mean'),
    geoperturb_mse=('geoperturb_r','mean'),gain=('gain_vs_scaling','mean'),
    n_drugs=('drug','nunique'),n_conditions=('drug','size')).reset_index()
summ['relative_gain']=summ.gain/summ.source_mse
save_csv(summ,HDEST/'all_classes.csv')
print('EXP-G',len(df),'rows; EXP-H',len(wide),'conditions',len(summ),'classes')
