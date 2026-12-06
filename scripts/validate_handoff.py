"""Read-only XLSX, mirror, split, frozen-number, and geometry QA."""
from __future__ import annotations
import csv, hashlib, json, math
from pathlib import Path
import openpyxl

ROOT=Path(__file__).resolve().parents[1]
manifest=json.loads((ROOT/'04_RUNNABLE_CODE/workbook_specs/manifest.json').read_text(encoding='utf-8'))
checks=[]
def check(name,ok,detail):
    checks.append((name,bool(ok),str(detail)))
    if not ok: print('FAIL',name,detail)

for book in manifest:
    p=Path(book['output'])
    check('workbook_present:'+book['name'],p.exists(),p)
    if not p.exists():continue
    try: wb=openpyxl.load_workbook(p,read_only=True,data_only=True)
    except Exception as e:check('open:'+book['name'],False,e);continue
    for spec in book['sheets']:
        s=wb[spec['name']]
        with (ROOT/spec['csv']).open(newline='',encoding='utf-8') as f:
            r=csv.reader(f);header=next(r);count=sum(1 for _ in r)
        it=s.iter_rows(values_only=False)
        first=next(it)
        sample=[]
        xlsx_count=1
        for row in it:
            xlsx_count+=1
            if len(sample)<5:sample.append(row)
        check('rows:'+book['name']+'/'+spec['name'],xlsx_count==count+1 and count==spec['rows'],f'xlsx={xlsx_count},csv={count+1}')
        check('header:'+book['name']+'/'+spec['name'],[x.value for x in first]==header and len(header)==len(set(header)),len(header))
        if spec['name'].startswith('PLOT'):
            check('display_value:'+book['name']+'/'+spec['name'],'display_value' in header or book['section']=='CATALOG','separate rounded display column')
        if count and spec['name'] not in {'README','PROVENANCE'}:
            cells=sample
            numeric_columns=[i for i,h in enumerate(header) if h in {'mse','gain','coverage','utilization','relative_gain','mean_mse','source_count','train_drugs','dose_nM','top_k','n_drugs','component','singular_value','ci_low','ci_high'}]
            for i in numeric_columns:
                vals=[row[i].value for row in cells if row[i].value is not None]
                if vals:check('numeric:'+book['name']+'/'+spec['name']+'/'+header[i],all(isinstance(v,(int,float)) and not isinstance(v,bool) for v in vals),vals[:2])
    wb.close()

def read(rel):return list(csv.DictReader((ROOT/rel).open(encoding='utf-8')))
e4=read('03_NUMERIC_DATA/EXISTING/finish/e4_summary.csv')
e=read('03_NUMERIC_DATA/EXP_E/by_seed_budget.csv')
historical=[r for r in e if r['seed']=='20261119' and r['calibration_budget'] in {'4','8'} and r['method']=='amplitude_calibration']
comparisons=[]
for r in historical:
    prior=next(x for x in e4 if x['budget']==r['calibration_budget'] and x['method']=='few_shot_gamma')
    comparisons.append(abs(float(prior['drug_mean_mse'])-float(r['mse'])))
check('e4_historical_preserved',len(historical)==2 and max(comparisons,default=1)<1e-12,f'max_abs_mse_delta={max(comparisons,default=1)}')
splits=read('06_REPRODUCIBILITY/SPLITS_AND_SEEDS.csv')
check('prespecified_splits',len(splits)==600 and {r['seed'] for r in splits if r['seed']}=={'13','42','2026','3407','20261119'},len(splits))
a=read('03_NUMERIC_DATA/EXP_A/by_condition.csv')
geo=[r for r in a if r['method']=='geoperturb_r' and r['in_space_energy'] and r['residual_energy']]
err=max((abs(float(r['relative_gain'])-float(r['coverage'])*float(r['utilization'])) for r in geo if r['coverage'] and r['utilization']),default=0)
check('geometry_identity_exp_a',err<1e-8,err)
for exp in 'ABCD':
    rows=read(f'03_NUMERIC_DATA/EXP_{exp}/pooled_geometry.csv')
    error=max((float(r['identity_error']) for r in rows),default=0)
    check('pooled_geometry_identity_exp_'+exp,error<1e-12,error)
d=read('03_NUMERIC_DATA/EXP_D/by_condition.csv')
check('exp_d_all_splits',{'original','seed_13','seed_42','seed_2026','seed_3407','seed_20261119'}.issubset({r['split_id'] for r in d}),len(d))
old=ROOT.parent/'geoperturb_finish_2026_11'
for rel,copy in [('paper/main.tex','05_SUBMISSION_SOURCES/MANUSCRIPT_SNAPSHOT/main.tex'),('final_manuscript.pdf','05_SUBMISSION_SOURCES/MANUSCRIPT_SNAPSHOT/final_manuscript.pdf'),('supplementary_information.pdf','05_SUBMISSION_SOURCES/SUPPLEMENT_SNAPSHOT/supplementary_information.pdf')]:
    def digest(p):
        h=hashlib.sha256()
        with p.open('rb') as f:
            for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
        return h.hexdigest()
    check('manuscript_snapshot:'+rel,digest(old/rel)==digest(ROOT/copy),copy)

out=ROOT/'06_REPRODUCIBILITY/QUALITY_CHECKS.md'
passed=sum(x[1] for x in checks)
lines=['# Quality checks','',f'{passed}/{len(checks)} checks passed. Read-only XLSX validation uses openpyxl; all XLSX were authored with @oai/artifact-tool.','', '| Check | Result | Detail |','|---|---|---|']
for name,ok,detail in checks:lines.append(f'| {name} | {"PASS" if ok else "FAIL"} | {str(detail).replace("|","/")[:170]} |')
out.write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(f'{passed}/{len(checks)} passed')
raise SystemExit(0 if passed==len(checks) else 1)
