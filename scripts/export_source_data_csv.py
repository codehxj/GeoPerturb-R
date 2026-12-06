"""Export already frozen figure Source Data workbook sheets to CSV.

This is a format export, not a recomputation of experimental results. It needs
the author-supplied Source_Data.zip extracted outside this code package.
"""
from pathlib import Path
import argparse, csv
from openpyxl import load_workbook

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source-data-dir',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    a=p.parse_args()
    a.output_dir.mkdir(parents=True,exist_ok=True)
    books=sorted(a.source_data_dir.glob('FIG0[2-6]_source_data.xlsx'))
    if len(books)!=5:raise SystemExit(f'Expected five main figure workbooks, found {len(books)}')
    for book in books:
        wb=load_workbook(book,read_only=True,data_only=True)
        for sh in wb:
            out=a.output_dir/f'{book.stem}_{sh.title}.csv'
            with out.open('w',encoding='utf-8-sig',newline='') as f:
                w=csv.writer(f);w.writerows(sh.values)
            print(out)
if __name__=='__main__':main()
