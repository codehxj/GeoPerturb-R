"""Write the five prespecified SciPlex3 identity splits before EXP-D scoring."""
import numpy as np
import pandas as pd
from handoff_common import *

_,_,original,_,_,_=load_sciplex()
names=sum(original.values(),[])
rows=[]
for part,drugs in original.items():
    for i,d in enumerate(drugs):
        rows.append(dict(dataset='SciPlex3',experiment_id='EXP_D',split_id='original',seed=np.nan,
                         drug_id=d,role=part,train_rank=i+1 if part=='train' else np.nan))
for seed in SEEDS:
    order=list(np.random.default_rng(seed).permutation(names))
    for part,drugs in [('train',order[:35]),('dev',order[35:55]),('test',order[55:])]:
        for i,d in enumerate(drugs):
            rows.append(dict(dataset='SciPlex3',experiment_id='EXP_D',split_id=f'seed_{seed}',seed=seed,
                             drug_id=d,role=part,train_rank=i+1 if part=='train' else np.nan))
df=pd.DataFrame(rows)
assert len(df)==600 and df.groupby('split_id').drug_id.nunique().eq(100).all()
save_csv(df,OUT/'06_REPRODUCIBILITY'/'SPLITS_AND_SEEDS.csv')
print('locked',len(df),'drug-role rows before EXP-D')
