"""Fetch only public PIE Tahoe metadata and row indices; no expression matrix."""
from pathlib import Path
import hashlib,json,requests

OUT=Path(__file__).resolve().parent/'tahoe_external'
OUT.mkdir(exist_ok=True)
repo='https://huggingface.co'
info=requests.get(repo+'/api/datasets/arcinstitute/PIE_tahoe100m',timeout=30).json()
sha=info['sha']
paths=['preprocessed/meta.json','preprocessed/contexts.yaml','preprocessed/ctx_ids.npy','preprocessed/pert_ids.npy']
rows=[]
for path in paths:
    url=f'{repo}/datasets/arcinstitute/PIE_tahoe100m/resolve/{sha}/{path}'
    r=requests.get(url,timeout=120);r.raise_for_status()
    dest=OUT/Path(path).name;dest.write_bytes(r.content)
    rows.append(dict(path=path,url=url,bytes=len(r.content),sha256=hashlib.sha256(r.content).hexdigest()))
(OUT/'source_manifest.json').write_text(json.dumps({'repo':'arcinstitute/PIE_tahoe100m','commit':sha,'files':rows},indent=2))
print('commit',sha,'files',[(x['path'],x['bytes']) for x in rows])
