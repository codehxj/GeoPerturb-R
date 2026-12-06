"""Compute group-factorizing coverage/utilization from condition energies."""
from __future__ import annotations
import csv
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
groups={
 'A':['dataset','recipient','source_count'],
 'B':['train_dose_nM','dose_nM','recipient'],
 'C':['source_mode','target_mode','recipient'],
 'D':['split_id','seed','train_drugs','recipient']
}
for exp,keys in groups.items():
    inp=ROOT/f'03_NUMERIC_DATA/EXP_{exp}/by_condition.csv'
    buckets=defaultdict(lambda:[0.,0.,0.,0,set()])
    for r in csv.DictReader(inp.open(encoding='utf-8')):
        if r['method']!='geoperturb_r':continue
        if any(not r[k] for k in ('residual_energy','in_space_energy','gain')):continue
        key=tuple(r[k] for k in keys)
        a=buckets[key]
        a[0]+=float(r['residual_energy']);a[1]+=float(r['in_space_energy']);a[2]+=float(r['gain']);a[3]+=1;a[4].add(r['drug_id'])
    out=ROOT/f'03_NUMERIC_DATA/EXP_{exp}/pooled_geometry.csv'
    with out.open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow([*keys,'method','residual_energy_sum','in_space_energy_sum','gain_sum','coverage','utilization','relative_gain','n_conditions','n_drugs','identity_error'])
        for key,(res,ins,gain,n,drugs) in sorted(buckets.items()):
            cov=ins/res if res else float('nan');util=gain/ins if ins else float('nan');rel=gain/res if res else float('nan')
            w.writerow([*key,'geoperturb_r',res,ins,gain,cov,util,rel,int(n),len(drugs),abs(rel-cov*util)])
    print(exp,len(buckets),'pooled groups')
