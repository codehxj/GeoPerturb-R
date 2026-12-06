"""Copy frozen manuscript, code, bibliography and numerical inputs into handoff."""
from pathlib import Path
import shutil
from handoff_common import ROOT,OLD,OUT

def copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    shutil.copy2(src,dst)

sub=OUT/'05_SUBMISSION_SOURCES'
for name in ('main.tex','main.pdf'):
    copy(OLD/'paper'/name,sub/'MANUSCRIPT_SNAPSHOT'/name)
copy(OLD/'final_manuscript.pdf',sub/'MANUSCRIPT_SNAPSHOT'/'final_manuscript.pdf')
copy(OLD/'paper'/'supplementary.tex',sub/'SUPPLEMENT_SNAPSHOT'/'supplementary.tex')
copy(OLD/'supplementary_information.pdf',sub/'SUPPLEMENT_SNAPSHOT'/'supplementary_information.pdf')
copy(OLD/'paper'/'references.bib',sub/'BIBLIOGRAPHY'/'references.bib')
for p in (OLD/'paper'/'tables').glob('*.tex'):copy(p,sub/'MANUSCRIPT_SNAPSHOT'/'tables'/p.name)
for p in (OLD/'paper'/'figures').glob('*.pdf'):copy(p,sub/'ORIGINAL_FIGURES_ARCHIVE'/p.name)
for p in (OLD/'paper'/'figures').glob('*.png'):copy(p,sub/'ORIGINAL_FIGURES_ARCHIVE'/p.name)

code=OUT/'04_RUNNABLE_CODE'/'ORIGINAL'
for p in (OLD).glob('*.py'):copy(p,code/'finish'/p.name)
for p in (OLD/'paper').glob('*.py'):copy(p,code/'paper'/p.name)
for p in (ROOT/'src'/'geoperturb_r').glob('*.py'):copy(p,code/'src_geoperturb_r'/p.name)
for p in (ROOT/'paper'/'geoperturb_r').glob('*.py'):copy(p,code/'legacy_paper'/p.name)

data=OUT/'03_NUMERIC_DATA'/'EXISTING'
for p in OLD.glob('*.csv'):copy(p,data/'finish'/p.name)
for p in (OLD/'tahoe_external').glob('*.csv'):copy(p,data/'tahoe_external'/p.name)
for p in (OLD/'tahoe_external').glob('*.json'):copy(p,data/'tahoe_external'/p.name)
for p in (OLD/'systematic_extension').rglob('*.csv'):copy(p,data/'systematic_extension'/p.relative_to(OLD/'systematic_extension'))
for p in (OLD/'systematic_extension').rglob('*.json'):copy(p,data/'systematic_extension'/p.relative_to(OLD/'systematic_extension'))
for p in (ROOT/'results'/'geoperturb_r').rglob('*.csv'):copy(p,data/'geoperturb_r'/p.relative_to(ROOT/'results'/'geoperturb_r'))
for p in (ROOT/'results'/'geoperturb_r').rglob('*.json'):copy(p,data/'geoperturb_r'/p.relative_to(ROOT/'results'/'geoperturb_r'))
for p in (ROOT/'paper'/'geoperturb_r'/'tables').glob('*.csv'):copy(p,data/'paper_tables'/p.name)
for p in (OLD/'tahoe_external').glob('*.npy'):copy(p,data/'tahoe_external'/p.name)
for p in (OLD/'systematic_extension'/'sciplex3').glob('*.npy'):copy(p,data/'systematic_extension'/'sciplex3'/p.name)
copy(ROOT/'data'/'processed'/'geoperturb_r'/'stage5_effects.npz',data/'geoperturb_r'/'stage5_effects.npz')
copy(OLD/'systematic_extension'/'sciplex3'/'genes.txt',data/'systematic_extension'/'sciplex3'/'genes.txt')
for p in (OLD).glob('*.md'):copy(p,OUT/'06_REPRODUCIBILITY'/'HISTORICAL_NOTES'/p.name)
print('archived manuscript, original figures, runnable code and frozen numeric inputs')
