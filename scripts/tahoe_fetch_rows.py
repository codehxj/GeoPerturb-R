"""Fetch only locked Tahoe delta_p rows via HTTP byte ranges."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib,io,json,time
import numpy as np
import pandas as pd
import requests
from numpy.lib import format as fmt

OUT=Path(__file__).resolve().parent/'tahoe_external'
lock=json.loads((OUT/'subset_lock.json').read_text())
manifest=json.loads((OUT/'source_manifest.json').read_text())
rows=pd.read_csv(OUT/'locked_rows.csv')
sha=manifest['commit']
url=f'https://huggingface.co/datasets/arcinstitute/PIE_tahoe100m/resolve/{sha}/preprocessed/delta_p.npy'
r=requests.get(url,headers={'Range':'bytes=0-127'},timeout=60);r.raise_for_status()
assert r.status_code==206 and len(r.content)==128
f=io.BytesIO(r.content)
assert fmt.read_magic(f)==(1,0)
shape,fortran,dtype=fmt.read_array_header_1_0(f)
header=f.tell()
assert shape==(56827,18151) and not fortran and dtype==np.dtype('<f4') and header==128
width=shape[1]*dtype.itemsize
indices=rows.row_index.to_numpy()
result=np.lib.format.open_memmap(OUT/'selected_delta_p.npy',mode='w+',dtype=np.float32,shape=(len(rows),shape[1]))
def get(i,row):
    a=header+int(row)*width;b=a+width-1
    for attempt in range(4):
        try:
            x=requests.get(url,headers={'Range':f'bytes={a}-{b}'},timeout=90)
            x.raise_for_status()
            if x.status_code!=206 or len(x.content)!=width or x.headers.get('Content-Range')!=f'bytes {a}-{b}/4125867636':
                raise RuntimeError(f'bad range {i}: {x.status_code}, {len(x.content)}, {x.headers.get("Content-Range")}')
            return i,np.frombuffer(x.content,dtype='<f4').copy(),hashlib.sha256(x.content).hexdigest()
        except Exception:
            if attempt==3:raise
            time.sleep(2**attempt)
hashes=[None]*len(rows)
with ThreadPoolExecutor(max_workers=12) as ex:
    futures=[ex.submit(get,i,row) for i,row in enumerate(indices)]
    done=0
    for future in as_completed(futures):
        i,x,h=future.result();result[i]=x;hashes[i]=h;done+=1
        if done%100==0:print('fetched',done,'/',len(rows),flush=True)
result.flush()
rows['row_sha256']=hashes
rows.to_csv(OUT/'locked_rows_with_hashes.csv',index=False)
(OUT/'response_manifest.json').write_text(json.dumps({'source_url':url,'shape':shape,'dtype':str(dtype),
 'selected_rows':len(rows),'selected_array_sha256':hashlib.sha256((OUT/'selected_delta_p.npy').read_bytes()).hexdigest()},indent=2))
print('complete',len(rows),result.shape,flush=True)
