import fs from 'node:fs';
import fsp from 'node:fs/promises';
import readline from 'node:readline';
import { SpreadsheetFile, Workbook } from '@oai/artifact-tool';

const manifest=JSON.parse(await fsp.readFile(new URL('./workbook_specs/manifest.json',import.meta.url),'utf8'));
const selected=process.argv[2];
const books=selected?manifest.filter(x=>x.name===selected):manifest;
if(!books.length) throw Error('No workbook matches '+selected);
for(const book of books){
  const wb=Workbook.create();
  for(const spec of book.sheets){
    const sh=wb.worksheets.add(spec.name);
    const rl=readline.createInterface({input:fs.createReadStream(spec.jsonl,{encoding:'utf8'}),crlfDelay:Infinity});
    let batch=[],start=0,header=null;
    for await(const line of rl){
      const row=JSON.parse(line);
      if(header===null){header=row;sh.getRangeByIndexes(0,0,1,row.length).values=[row];start=1;continue;}
      batch.push(row);
      if(batch.length>=500){sh.getRangeByIndexes(start,0,batch.length,header.length).values=batch;start+=batch.length;batch=[];}
    }
    if(batch.length){sh.getRangeByIndexes(start,0,batch.length,header.length).values=batch;start+=batch.length;}
    if(start-1!==spec.rows)throw Error(`${book.name}/${spec.name}: row count ${start-1} != ${spec.rows}`);
    sh.freezePanes.freezeRows(1);
    const hr=sh.getRangeByIndexes(0,0,1,header.length);
    hr.format={fill:'#1D3557',font:{name:'Aptos',bold:true,color:'#FFFFFF'}};
    // The public table API supplies Excel AutoFilter without altering values.
    if(start>1 && spec.rows<=100000){
      try{sh.tables.add(sh.getRangeByIndexes(0,0,start,header.length),true,`T_${book.name}_${spec.name}`.replace(/[^A-Za-z0-9_]/g,'_').slice(0,200));}
      catch(e){process.stderr.write(`filter unavailable ${book.name}/${spec.name}: ${e.message}\n`);}
    }
    process.stdout.write(`${book.name}/${spec.name}: ${spec.rows} rows\n`);
  }
  wb.recalculate();
  const out=await SpreadsheetFile.exportXlsx(wb);
  await out.save(book.output);
  process.stdout.write(`SAVED ${book.output}\n`);
}
