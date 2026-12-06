# Raw data manifest

The public dataset pages govern licensing and access terms; verify the terms there before redistribution. Large H5AD files are referenced in place, not copied into this handoff. SHA256 was computed for each listed local input.

| Local project path | Public source | Status | Bytes | SHA256 | Notes |
|---|---|---:|---:|---|---|
| data/raw/gse306429/GSE306429_combined_pseudobulk.h5ad | https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE306429 | present | 119871669 | ca113616caae7619c12b9acb0ed47c8abcd0867c3932f02b6316a83db32d2644 | ILD1/ILD2 original pseudobulk source |
| data/raw/external_geometry/SrivatsanTrapnell2020_sciplex3.h5ad | https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE139944 | present | 2526631614 | 603ed16c5e25401c8a7f5bb0b2b045179701017d65dcfc6aeea71722a66cd10a | SciPlex3 local resource; see original preprocessing scripts for exact subset |
| research_extensions/geoperturb_finish_2026_11/tahoe_external/selected_delta_p.npy | https://huggingface.co/datasets/arcinstitute/PIE_tahoe100m/tree/0d5089a2b4f13239383f135ef8e2db2462a00808/preprocessed | present | 58083328 | c6f35cb27cd605060ea533cd9fa5fbf1515176d2bc290fa58df3229559d7e71c | Tahoe pinned commit 0d5089a2b4f13239383f135ef8e2db2462a00808; selected locked byte-range rows only |

Tahoe row identities and hashes: `03_NUMERIC_DATA/EXISTING/tahoe_external/locked_rows_with_hashes.csv`; lock and fetch code: `04_RUNNABLE_CODE/ORIGINAL`. SciPlex3 locked units: `03_NUMERIC_DATA/EXISTING/systematic_extension/sciplex3/experimental_units.csv`.
