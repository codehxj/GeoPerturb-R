"""Descriptive between-seed summaries; never select a favorable seed."""
import csv, statistics
from collections import defaultdict
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def aggregate(inp,out,group_keys,skip_original=False):
    rows=list(csv.DictReader((ROOT/inp).open(encoding='utf-8')))
    d=defaultdict(list)
    for r in rows:
        if skip_original and r.get('split_id')=='original':continue
        d[tuple(r[k] for k in group_keys)].append(r)
    with (ROOT/out).open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f);w.writerow([*group_keys,'n_seeds','mean_mse','sd_mse','min_mse','max_mse','mean_gain','sd_gain','mean_benefiting_drugs'])
        for key,rs in sorted(d.items()):
            ms=[float(r['mse']) for r in rs];gs=[float(r['gain']) for r in rs]
            wins=[float(r['benefiting_drugs']) for r in rs if r.get('benefiting_drugs')]
            w.writerow([*key,len(rs),statistics.mean(ms),statistics.stdev(ms) if len(ms)>1 else 0,min(ms),max(ms),statistics.mean(gs),statistics.stdev(gs) if len(gs)>1 else 0,statistics.mean(wins) if wins else ''])
    print(out,len(d))

aggregate('03_NUMERIC_DATA/EXP_D/by_split_budget.csv','03_NUMERIC_DATA/EXP_D/by_budget_across_splits.csv',['train_drugs','method'],True)
aggregate('03_NUMERIC_DATA/EXP_E/by_seed_budget.csv','03_NUMERIC_DATA/EXP_E/by_budget_across_seeds.csv',['calibration_budget','method'])
