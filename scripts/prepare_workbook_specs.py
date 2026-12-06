"""Prepare typed sheet streams and exact UTF-8 CSV mirrors for artifact-tool XLSX export."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / '03_NUMERIC_DATA'
MIRROR = ROOT / '02_CSV_MIRROR'
SPECS = ROOT / '04_RUNNABLE_CODE' / 'workbook_specs'
MIRROR.mkdir(exist_ok=True)
SPECS.mkdir(exist_ok=True)

def source(rel):
    p = DATA / rel
    if not p.exists():
        raise FileNotFoundError(p)
    return p

def convert(k, v):
    if v == '':
        return None
    if k.endswith('_id') or k in {'seed', 'split_id', 'source_subset_id', 'gene_id', 'drug', 'drug_id', 'component'}:
        if k == 'component':
            try: return int(v)
            except ValueError: return v
        return v
    if v.lower() in {'true', 'false'}:
        return v.lower() == 'true'
    try:
        x = float(v)
        if x == x and abs(x) != float('inf'):
            return int(x) if x.is_integer() and not any(z in k for z in ['mse','gain','energy','ratio','coverage','utilization','cosine','pearson','spearman','alpha','gamma','lam','scale','value','ci_','error','strength','agreement','disagreement','singular','coefficient','q25','q50','q75']) else x
    except ValueError:
        pass
    return v

books = []
panel_rows = []
provenance_rows = []

def add_book(name, section, mapping, description, dataset, experiment, caveat):
    sheets=[]
    mapping = [('README', None), *mapping, ('PROVENANCE', None)]
    for sheet_name, rel in mapping:
        if len(sheet_name) > 31: raise ValueError(sheet_name)
        mirror = MIRROR / f'{name}__{sheet_name}.csv'
        stream = SPECS / f'{name}__{sheet_name}.jsonl'
        if sheet_name == 'README':
            header=['field','value']
            rows=[['workbook',name],['research_question',description],['dataset',dataset],['experiment_id',experiment],['data_contract','source observed; target hidden at fit and prediction'],['status','completed; exploratory new analysis' if section=='NEW' else 'frozen historical result'],['caution',caveat],['full_precision','Full precision numeric cells; plot display rounding belongs to figure software.'],['csv_mirror',str(MIRROR.relative_to(ROOT))]]
        elif sheet_name == 'PROVENANCE':
            header=['dataset','experiment_id','sheet_name','source_file','source_script','status','analysis_date']
            rows=[[dataset,experiment,sn,str(source(sr).relative_to(ROOT)) if sr else '',f'04_RUNNABLE_CODE/exp_{experiment[-1].lower()}_*.py' if section=='NEW' else '04_RUNNABLE_CODE/ORIGINAL', 'exploratory' if section=='NEW' else 'frozen','2026-11-19'] for sn,sr in mapping if sr]
        else:
            with source(rel).open(newline='',encoding='utf-8-sig') as f:
                reader=csv.reader(f)
                header=next(reader)
                rows=list(reader)
            if len(header)!=len(set(header)): raise ValueError(f'duplicate header: {rel}')
            if sheet_name.startswith('PLOT'):
                ycol=next((h for h in ['mean_mse','mse','geoperturb_mse','relative_gain','gain','coverage','singular_value','weight','gamma','test_mse','strong_gene_mse','Mean full-gene MSE'] if h in header),'')
                if ycol:
                    yi=header.index(ycol)
                    header.append('display_value')
                    for row in rows:
                        try:row.append(f'{float(row[yi]):.4g}' if row[yi] else '')
                        except ValueError:row.append('')
        with mirror.open('w',newline='',encoding='utf-8') as f, stream.open('w',encoding='utf-8') as j:
            w=csv.writer(f); w.writerow(header)
            j.write(json.dumps(header,ensure_ascii=False)+'\n')
            for row in rows:
                w.writerow(row)
                j.write(json.dumps([convert(k,v) for k,v in zip(header,row)],ensure_ascii=False,separators=(',',':'))+'\n')
        count=len(rows)
        sheets.append({'name':sheet_name,'jsonl':str(stream),'csv':str(mirror.relative_to(ROOT)),'rows':count,'cols':len(header),'source':rel})
        if sheet_name.startswith('PLOT'):
            x = next((h for h in ['source_count','train_dose_nM','calibration_budget','train_drugs','top_k','component','dose_nM','recipient','method'] if h in header),'')
            y = next((h for h in ['mean_mse','mse','geoperturb_mse','relative_gain','gain','coverage','singular_value','weight','gamma','test_mse','strong_gene_mse','Mean full-gene MSE'] if h in header),'')
            group=','.join(h for h in ['dataset','recipient','method','seed','dose_nM','source_subset_id','source_mode','target_mode'] if h in header and h!=x)
            panel_rows.append([f'{name}:{sheet_name}', 'Main/Supp candidate',description,dataset,experiment,'points/lines/heatmap as appropriate',x,y,group,','.join(h for h in ['sd_subset_mse','ci_low','ci_high'] if h in header),f'01_FIGURE_EXCEL/{section}/{name}.xlsx',sheet_name,str(mirror.relative_to(ROOT)),count,'exploratory' if section=='NEW' else 'frozen',description,caveat,'04_RUNNABLE_CODE/'+('exp_'+experiment[-1].lower()+'_*.py' if section=='NEW' else 'ORIGINAL')])
        if rel:
            provenance_rows.append([dataset,experiment,name,sheet_name,str(source(rel).relative_to(ROOT)),count,'exploratory' if section=='NEW' else 'frozen'])
    books.append({'name':name,'section':section,'output':str(ROOT/'01_FIGURE_EXCEL'/section/(name+'.xlsx')),'sheets':sheets})

exp = {
 'A':('SOURCE_AVAILABILITY','Tahoe+SciPlex3','Available source number and composition', [('PLOT_01','EXP_A/by_source_count.csv'),('PLOT_02','EXP_A/by_subset.csv'),('PLOT_03','EXP_A/pooled_geometry.csv'),('BY_CONDITION','EXP_A/by_condition.csv'),('BY_RECIPIENT','EXP_A/by_subset.csv'),('BY_SEED','EXP_A/source_subsets.csv'),('STATS','EXP_A/by_source_count.csv'),('MODEL_SELECTION','EXP_A/model_selection.csv')], 'Tahoe pooled responses; SciPlex3 pooled responses; subset means differ from ratio of pooled energies.'),
 'B':('DOSE_TRANSFER','SciPlex3','Training dose versus held drug test dose', [('PLOT_01','EXP_B/by_dose_recipient.csv'),('PLOT_02','EXP_B/pooled_geometry.csv'),('BY_CONDITION','EXP_B/by_condition.csv'),('BY_DRUG','EXP_B/by_drug.csv'),('BY_DOSE','EXP_B/by_dose_recipient.csv'),('STATS','EXP_B/by_dose_recipient.csv'),('MODEL_SELECTION','EXP_B/model_selection.csv')], 'Queries use observed source responses at evaluation dose.'),
 'C':('REPEAT_SENSITIVITY','SciPlex3','Treatment well repeat sensitivity', [('PLOT_01','EXP_C/by_repeat_mode.csv'),('PLOT_02','EXP_C/by_recipient.csv'),('PLOT_03','EXP_C/pooled_geometry.csv'),('BY_CONDITION','EXP_C/by_condition.csv'),('BY_RECIPIENT','EXP_C/by_recipient.csv'),('STATS','EXP_C/by_repeat_mode.csv'),('MODEL_SELECTION','EXP_C/frozen_model_selection.csv')], 'Source/recipient treatment plates differ; matched controls can be reused; not independent biological validation.'),
 'D':('SPLIT_BUDGET','SciPlex3','Drug split and paired training budget robustness', [('PLOT_01','EXP_D/by_split_budget.csv'),('PLOT_02','EXP_D/by_recipient.csv'),('PLOT_03','EXP_D/pooled_geometry.csv'),('PLOT_04','EXP_D/by_budget_across_splits.csv'),('BY_CONDITION','EXP_D/by_condition.csv'),('BY_DRUG','EXP_D/by_drug.csv'),('BY_RECIPIENT','EXP_D/by_recipient.csv'),('BY_SEED','EXP_D/by_split_budget.csv'),('STATS','EXP_D/by_budget_across_splits.csv'),('MODEL_SELECTION','EXP_D/model_selection.csv')], 'Original split retained separately; five prespecified new seeds; test-fold extensions are exploratory.'),
 'E':('ILD2_CALIBRATION','ILD2','Drug-disjoint few-shot calibration budget curve', [('PLOT_01','EXP_E/by_seed_budget.csv'),('PLOT_02','EXP_E/calibration_fits.csv'),('PLOT_03','EXP_E/by_budget_across_seeds.csv'),('BY_CONDITION','EXP_E/by_condition.csv'),('BY_DRUG','EXP_E/by_drug.csv'),('BY_SEED','EXP_E/by_seed_budget.csv'),('STATS','EXP_E/by_budget_across_seeds.csv')], 'Historical 4/8-drug E4 values frozen; repeated calibration selection exploratory.'),
 'F':('GENE_SPECTRUM','SciPlex3+ILD1+Tahoe','Training-defined response genes and full residual SVD spectrum', [('PLOT_01','EXP_F/gene_panel_summary.csv'),('PLOT_02','EXP_F/spectrum_by_component.csv'),('BY_CONDITION','EXP_F/gene_panel_by_condition.csv'),('BY_RECIPIENT','EXP_F/gene_panel_summary.csv'),('BY_GENE','EXP_F/training_gene_rank.csv'),('BY_COMPONENT_CONDITION','EXP_F/spectrum_by_component_condition.csv'),('ARRAY_INDEX','EXP_F/prediction_array_index.csv'),('STATS','EXP_F/spectrum_by_component.csv')], 'Test target projection is retrospective; training gene ranks use training drugs only.'),
 'G':('STRENGTH_NOISE','SciPlex3','Training-defined source strength and repeat disagreement strata', [('PLOT_01','EXP_G/by_source_strength.csv'),('PLOT_02','EXP_G/by_repeat_noise_retrospective.csv'),('BY_CONDITION','EXP_G/by_condition.csv'),('STATS','EXP_G/by_source_strength.csv')], 'Repeat disagreement is retrospective.'),
 'H':('DRUG_CLASSES','SciPlex3','All pre-existing pathway-level-1 drug classes', [('PLOT_01','EXP_H/all_classes.csv'),('BY_CONDITION','EXP_H/by_condition.csv'),('BY_DRUG','EXP_H/by_drug_class.csv'),('STATS','EXP_H/all_classes.csv')], 'Drug-level annotation only; no unverified gene pathway mapping.')
}
for letter,(name,dataset,desc,mapping,caution) in exp.items():
    add_book(f'EXP_{letter}_{name}','NEW',mapping,desc,dataset,f'EXP-{letter}',caution)

existing={
 'FIG01_GEOMETRY':[('PLOT_01','EXISTING/finish/e5_group_summary.csv'),('DETAIL','EXISTING/finish/e5_condition_decomposition.csv')],
 'FIG02_ILD1':[('PLOT_01','EXISTING/geoperturb_r/ild1/complete_comparison.csv'),('BY_DRUG','EXISTING/geoperturb_r/ild1/test_drug_improvement.csv'),('BY_RECIPIENT','EXISTING/geoperturb_r/ild1/test_background_improvement.csv')],
 'FIG03_REPEAT_WEIGHT':[('PLOT_01','EXISTING/geoperturb_r/attribution/residual_attribution.csv'),('PLOT_02','EXISTING/paper_tables/ild1_training_weights.csv'),('DETAIL','EXISTING/geoperturb_r/ild1/training_fit_diagnostics.csv')],
 'FIG04_CROSS_ARM':[('PLOT_01','EXISTING/finish/e4_summary.csv'),('PLOT_02','EXISTING/finish/e5_group_summary.csv'),('BY_DRUG','EXISTING/finish/e4_drug_scores.csv'),('BY_CONDITION','EXISTING/finish/e4_condition_scores.csv'),('GEOMETRY_DETAIL','EXISTING/finish/e5_condition_decomposition.csv')],
 'FIG05_TAHOE':[('PLOT_01','EXISTING/tahoe_external/background_geometry.csv'),('PLOT_02','EXISTING/tahoe_external/rank_summary.csv'),('BY_CONDITION','EXISTING/tahoe_external/condition_scores.csv'),('RANK_DETAIL','EXISTING/tahoe_external/geometry_rank_conditions.csv')],
 'FIG06_SYSTEMATIC':[('PLOT_01','EXISTING/systematic_extension/sciplex3/method_summary.csv'),('PLOT_02','EXISTING/systematic_extension/sciplex3/background_geometry.csv'),('PLOT_03','EXISTING/systematic_extension/tahoe/seed_budget_summary.csv'),('BY_CONDITION','EXISTING/systematic_extension/sciplex3/condition_scores.csv'),('TAHOE_DETAIL','EXISTING/systematic_extension/tahoe/condition_scores.csv')],
 'SUPP01_TAHOE_CAPACITY':[('PLOT_01','EXISTING/systematic_extension/tahoe/geometry_summary.csv'),('DETAIL','EXISTING/systematic_extension/tahoe/fixed_operator_geometry.csv')],
 'SUPP02_SCIPLEX_GAIN':[('PLOT_01','EXISTING/systematic_extension/sciplex3/condition_scores.csv'),('DETAIL','EXISTING/systematic_extension/sciplex3/dose_summary.csv')],
 'SUPP03_LOW_RANK':[('PLOT_01','EXISTING/systematic_extension/sciplex3/low_rank_prediction.csv'),('PLOT_02','EXISTING/systematic_extension/sciplex3/fixed_rank_geometry.csv')],
 'SUPP04_FUNCTIONAL':[('PLOT_01','EXISTING/systematic_extension/sciplex3/functional_summary.csv'),('PLOT_02','EXISTING/systematic_extension/sciplex3/predefined_class_summary.csv')],
 'TABLES_MAIN_SI':[('PLOT_01','EXISTING/paper_tables/main_baselines.csv'),('PLOT_02','EXISTING/paper_tables/transfer_geometry.csv'),('E4_BOOTSTRAP','EXISTING/finish/e4_drug_bootstrap.csv'),('TAHOE_BOOTSTRAP','EXISTING/tahoe_external/drug_bootstrap.csv'),('SCIPLEX_BOOTSTRAP','EXISTING/systematic_extension/sciplex3/drug_bootstrap.csv')]
}
for name,mapping in existing.items():
    add_book(name,'EXISTING',mapping,'Frozen manuscript figure/table source values','ILD1/ILD2/Tahoe/SciPlex3','FROZEN','Original manuscript values retained; labels and aggregation follow original source CSV.')

# The artifact-tool in-memory workbook model exceeds the default Node heap for
# multi-million-cell sheets. Preserve every row in Excel by sharding only large
# detail sheets into companion workbooks, with full-precision CSV mirrors.
sharded=[]
for book in list(books):
    keep=[]
    for spec in book['sheets']:
        if spec['rows']<=12000 or spec['name'].startswith('PLOT'):
            keep.append(spec);continue
        src=Path(spec['jsonl'])
        with src.open(encoding='utf-8') as f:
            header=f.readline().rstrip('\n')
            part=0
            while True:
                chunk=[f.readline() for _ in range(10000)]
                chunk=[x for x in chunk if x]
                if not chunk:break
                part+=1
                shardname=f"{book['name']}_{spec['name']}_{part:02d}"
                stream=SPECS/(shardname+'__DETAIL.jsonl')
                mirror=MIRROR/(shardname+'__DETAIL.csv')
                with stream.open('w',encoding='utf-8') as j, mirror.open('w',newline='',encoding='utf-8') as c:
                    j.write(header+'\n')
                    w=csv.writer(c);w.writerow(json.loads(header))
                    for line in chunk:
                        j.write(line)
                        w.writerow(['' if x is None else x for x in json.loads(line)])
                sharded.append({'name':shardname,'section':book['section'],'output':str(ROOT/'01_FIGURE_EXCEL'/book['section']/(shardname+'.xlsx')),'sheets':[{'name':'DETAIL','jsonl':str(stream),'csv':str(mirror.relative_to(ROOT)),'rows':len(chunk),'cols':spec['cols'],'source':spec['source']}]})
        indexname=spec['name']+'_CSV_ONLY_INDEX'
        idxstream=SPECS/(book['name']+'__'+indexname+'.jsonl')
        idxcsv=MIRROR/(book['name']+'__'+indexname+'.csv')
        idxrows=[[book['name']+'_'+spec['name']+f'_{i:02d}.xlsx', min(10000,spec['rows']-(i-1)*10000),str(ROOT/'01_FIGURE_EXCEL'/book['section']/(book['name']+'_'+spec['name']+f'_{i:02d}.xlsx'))] for i in range(1,(spec['rows']+9999)//10000+1)]
        with idxstream.open('w',encoding='utf-8') as j,idxcsv.open('w',newline='',encoding='utf-8') as c:
            hdr=['detail_workbook','rows','absolute_path'];j.write(json.dumps(hdr)+'\n');w=csv.writer(c);w.writerow(hdr)
            for row in idxrows:j.write(json.dumps(row)+'\n');w.writerow(row)
        keep.append({'name':indexname[:31],'jsonl':str(idxstream),'csv':str(idxcsv.relative_to(ROOT)),'rows':len(idxrows),'cols':3})
    book['sheets']=keep
books.extend(sharded)

def write_catalog(name,header,rows):
    csvpath=MIRROR/f'{name}__PLOT_01.csv'; js=SPECS/f'{name}__PLOT_01.jsonl'
    with csvpath.open('w',newline='',encoding='utf-8') as f,js.open('w',encoding='utf-8') as j:
        w=csv.writer(f);w.writerow(header);j.write(json.dumps(header)+'\n')
        for row in rows:
            w.writerow(row);j.write(json.dumps([convert(k,str(v)) for k,v in zip(header,row)],ensure_ascii=False)+'\n')
    books.append({'name':name,'section':'CATALOG','output':str(ROOT/'00_CATALOG'/(name+'.xlsx')),'sheets':[{'name':'PLOT_01','jsonl':str(js),'csv':str(csvpath.relative_to(ROOT)),'rows':len(rows),'cols':len(header)}]})

write_catalog('MASTER_PANEL_INDEX',['panel_id','paper_section','research_question','dataset','experiment','plot_type_suggestion','x_col','y_col','group_cols','errorbar_cols','xlsx_path','sheet_name','csv_path','row_count','confirmatory_or_exploratory','key_message','caution','source_script'],panel_rows)
metrics=[
 ['mse','mean squared error','mean over genes per condition','lower','gene effect squared','condition/identity','nan -> blank'],
 ['gain','source-scaling MSE minus model MSE','scale_mse - mse','positive means improvement','gene effect squared','same rows and same weighting','not a percentage'],
 ['relative_gain','relative transfer gain','gain / scale_mse','positive means improvement','fraction','same aggregation level as numerator','undefined when scale_mse near zero'],
 ['coverage','representation coverage','in_space_energy / residual_energy','0 to 1','fraction','fixed training residual space; retrospective','ratio of pooled energies for group factorization'],
 ['utilization','transfer utilization','gain / in_space_energy','positive means useful correction','unitless','retrospective','undefined when in_space_energy near zero'],
 ['alignment','correction direction cosine','dot(Pe,c)/(norm(Pe)*norm(c))','positive aligned','cosine','condition','undefined for zero vectors'],
 ['magnitude_ratio','correction magnitude ratio','norm(c)/norm(Pe)','nonnegative','ratio','condition','undefined for zero projection'],
 ['ci_low','lower descriptive bootstrap bound','drug resampling percentile','lower bound','same as metric','drug cluster','bootstrap is descriptive'],
 ['ci_high','upper descriptive bootstrap bound','drug resampling percentile','upper bound','same as metric','drug cluster','bootstrap is descriptive'],
 ['response_cosine','response direction cosine','dot(y,yhat)/(norm(y)*norm(yhat))','higher','cosine','condition','zero-vector conventions from source code'],
 ['sign_agreement','gene effect sign agreement','mean(sign(y)==sign(yhat))','higher','fraction','training-defined gene panel','only on selected genes']]
write_catalog('METRIC_DICTIONARY',['metric','meaning','formula','direction','unit','aggregation','caution'],metrics)
exprows=[[f'EXP-{k}',v[1],v[2],f'01_FIGURE_EXCEL/NEW/EXP_{k}_{v[0]}.xlsx','completed','exploratory',v[4]] for k,v in exp.items()]
write_catalog('EXPERIMENT_INDEX',['experiment_id','dataset','question','xlsx_path','status','evidence_class','caution'],exprows)
with (SPECS/'manifest.json').open('w',encoding='utf-8') as f: json.dump(books,f,ensure_ascii=False,indent=2)
with (ROOT/'06_REPRODUCIBILITY'/'ANALYSIS_PROVENANCE.csv').open('w',newline='',encoding='utf-8') as f:
    w=csv.writer(f);w.writerow(['dataset','experiment_id','workbook','sheet_name','source_file','row_count','status']);w.writerows(provenance_rows)
print(len(books),'workbooks',len(panel_rows),'plot panels',sum(s['rows'] for b in books for s in b['sheets']),'data rows')
