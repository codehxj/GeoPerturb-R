"""Lock a Tahoe subset from metadata only, before reading any response values."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent/'tahoe_external'
m=json.loads((OUT/'meta.json').read_text())
ctx=np.load(OUT/'ctx_ids.npy');pert=np.load(OUT/'pert_ids.npy')
id_ctx={v:k for k,v in m['context_to_id'].items()}
id_pert={v:k for k,v in m['pert_to_id'].items()}
# First eight fully covered cell lines in published context order; no expression accessed.
contexts=[i for i in sorted(id_ctx) if int((ctx==i).sum())==m['num_perts']][:8]
assert len(contexts)==8
records=[]
for pid,label in id_pert.items():
    if not label.endswith('_0.5uM'):continue
    drug=label.rsplit('_',1)[0]
    rows=np.flatnonzero(pert==pid)
    by_ctx={int(ctx[i]):int(i) for i in rows if int(ctx[i]) in contexts}
    if len(by_ctx)==8:
        records.append((drug,label,pid,by_ctx))
records.sort(key=lambda r:hashlib.sha256(('tahoe-v1|'+r[0]).encode()).hexdigest())
chosen=records[:100]
assert len(chosen)==100 and len({x[0] for x in chosen})==100
split={'train':[x[0] for x in chosen[:35]],'dev':[x[0] for x in chosen[35:55]],
       'test':[x[0] for x in chosen[55:]]}
rows=[]
for drug,label,pid,by_ctx in chosen:
    for cid in contexts:
        rows.append(dict(drug=drug,perturbation=label,pert_id=pid,context=id_ctx[cid],ctx_id=cid,
                         row_index=by_ctx[cid],split=next(k for k,v in split.items() if drug in v)))
pd.DataFrame(rows).to_csv(OUT/'locked_rows.csv',index=False)
lock={'selection_rule':'first eight fully covered contexts by published context id; 100 hash-ordered drugs with 0.5uM response in all eight; 35/20/45 drug identity split',
      'contexts':[id_ctx[i] for i in contexts],'dose':'0.5uM','n_drugs':100,'n_rows':800,
      'split':split,'meta_sha256':hashlib.sha256((OUT/'meta.json').read_bytes()).hexdigest(),
      'ctx_ids_sha256':hashlib.sha256((OUT/'ctx_ids.npy').read_bytes()).hexdigest(),
      'pert_ids_sha256':hashlib.sha256((OUT/'pert_ids.npy').read_bytes()).hexdigest()}
(OUT/'subset_lock.json').write_text(json.dumps(lock,indent=2))
print('contexts',lock['contexts'],'drugs',len(chosen),'rows',len(rows))
