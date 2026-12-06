"""Read-only smoke and frozen-result consistency checks for the organized layout."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import h5py
from benchmark import load_effects,source_mean
from frozen_round2 import build,predict

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'data/processed/geoperturb_r/stage5_effects.npz'
RESULT=ROOT/'results/geoperturb_r'
effects,drugs,bgs,genes=load_effects(DATA)
z=np.load(DATA)
reps={(d,b):z['replicate_effects'][i,j].astype(float) for i,d in enumerate(drugs) for j,b in enumerate(bgs) if (d,b) in effects}
split=json.loads((RESULT/'selection/split.json').read_text())
assert (len(drugs),len(bgs),len(genes))==(52,8,13290)
assert tuple(map(len,(split['train'],split['dev'],split['test'])))==(31,10,11)
with h5py.File(ROOT/'data/raw/gse306429/GSE306429_combined_pseudobulk.h5ad') as f:
    assert f['X'].shape[1]==13290
emb=np.load(ROOT/'embeddings/state_geometry/op3/state_biological_1024.npy',mmap_mode='r')
assert emb.shape[1]==1024
baseline=pd.read_csv(RESULT/'ild1/complete_comparison.csv')
fixed=baseline[(baseline.split=='test')&(baseline.model=='residual_ridge_guided')].set_index(['drug','background']).mse
for b in bgs:
    model=build(effects,reps,split['train'],bgs,b,0,1.,True,'ridge')
    for d in split['test']:
        x=source_mean(effects,d,b,bgs)
        if x is None or (d,b) not in effects:continue
        got=np.mean((predict(model,x,.5)-effects[(d,b)])**2)
        assert np.isclose(got,fixed.loc[(d,b)],atol=1e-12)
assert len(fixed)==88
print('Data, H5AD, STATE embedding and 88 frozen guided predictions verified.')
