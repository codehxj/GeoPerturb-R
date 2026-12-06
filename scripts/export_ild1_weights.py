"""Reconstruct Figure 3 training weights from its unchanged original recipe."""
import csv, json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parents[1]/'03_NUMERIC_DATA/EXISTING/paper_tables/ild1_training_weights.csv'
q=np.load(ROOT/'data/processed/geoperturb_r/stage5_effects.npz')
split=json.loads((ROOT/'results/geoperturb_r/selection/split.json').read_text())
names=q['drugs'].astype(str).tolist();bgs=q['backgrounds'].astype(str).tolist();rep=q['replicate_effects']
rows=[]
for b in bgs:
    vals=[]
    for d in split['train']:
        v=rep[names.index(d),bgs.index(b)]
        if np.isfinite(v).all():vals.append((d,float(np.mean((v[0]-v[1])**2))))
    floor=np.median([v for _,v in vals]);w=np.array([1/max(v,floor) for _,v in vals]);w/=w.mean()
    rows.extend((b,d,v,float(ww),float(floor)) for (d,v),ww in zip(vals,w))
with OUT.open('w',newline='',encoding='utf-8') as f:
    wr=csv.writer(f);wr.writerow(['background','drug','disagreement','weight','median_floor']);wr.writerows(rows)
print(len(rows),'ILD1 training weight rows')
