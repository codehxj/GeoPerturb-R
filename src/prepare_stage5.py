"""Read-only conversion of locked stage5 ILD1 matched-control effects."""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage5", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    root = a.stage5
    h5 = Path(__file__).resolve().parents[2] / "data/raw/gse306429/GSE306429_combined_pseudobulk.h5ad"
    meta = pd.read_csv(root / "eligible_wells_metadata_only.csv", dtype={"dose_key": str, "replicate": str})
    lock = json.loads((root / "pre_response_lock.json").read_text())
    digest = hashlib.sha256(h5.read_bytes()).hexdigest()
    if digest != lock["h5_sha256"]:
        raise ValueError("Stage5 source checksum mismatch")
    with h5py.File(h5) as f:
        cats = f["obs/bio_sample_id/categories"][()]
        codes = f["obs/bio_sample_id/codes"][()]
        ids = [cats[int(i)].decode() for i in codes]
        X = f["X"][()].astype(np.float32)
        # Gene identifiers are the deposited var index, in original order.
        key = "var/_index" if "var/_index" in f else "var/index"
        genes = np.asarray([x.decode() if isinstance(x, bytes) else str(x) for x in f[key][()]])
    lookup = {s: i for i, s in enumerate(ids)}
    drugs = sorted(meta.compound_name.unique())
    backgrounds = sorted(meta.cell_id.unique())
    di = {d: i for i, d in enumerate(drugs)}
    bi = {b: i for i, b in enumerate(backgrounds)}
    Y = np.full((len(drugs), len(backgrounds), 2, len(genes)), np.nan, dtype=np.float32)
    for r in meta.itertuples():
        Y[di[r.compound_name], bi[r.cell_id], int(r.replicate) - 1] = (
            X[lookup[r.bio_sample_id]] - X[lookup[r.matched_dmso_bio_sample_id]])
    if np.isfinite(Y).all(axis=-1).sum() != 830:
        raise ValueError("Unexpected selected-well count")
    effects = np.nanmean(Y, axis=2)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.out, effects=effects, replicate_effects=Y,
                        drugs=np.asarray(drugs), backgrounds=np.asarray(backgrounds), genes=genes)
    print(json.dumps({"drugs": len(drugs), "backgrounds": len(backgrounds),
                      "genes": len(genes), "observed_conditions": int(np.isfinite(effects).all(axis=-1).sum()),
                      "source_sha256": digest}))


if __name__ == "__main__":
    main()
