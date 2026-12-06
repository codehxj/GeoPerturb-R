# Analysis input manifest

The upstream resources and expected checkout-relative paths are listed below. Checksums identify the specific prepared files recorded for the analysis. Access and redistribution terms are described by each upstream provider.

| Local project path | Public source | Bytes | SHA256 | Notes |
|---|---|---:|---|---|
| data/raw/gse306429/GSE306429_combined_pseudobulk.h5ad | https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE306429 | 119871669 | ca113616caae7619c12b9acb0ed47c8abcd0867c3932f02b6316a83db32d2644 | ILD1/ILD2 original pseudobulk source |
| data/raw/external_geometry/SrivatsanTrapnell2020_sciplex3.h5ad | https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE139944 | 2526631614 | 603ed16c5e25401c8a7f5bb0b2b045179701017d65dcfc6aeea71722a66cd10a | SciPlex3 local resource; see original preprocessing scripts for exact subset |
| research_extensions/geoperturb_finish_2026_11/tahoe_external/selected_delta_p.npy | https://huggingface.co/datasets/arcinstitute/PIE_tahoe100m/tree/0d5089a2b4f13239383f135ef8e2db2462a00808/preprocessed | 58083328 | c6f35cb27cd605060ea533cd9fa5fbf1515176d2bc290fa58df3229559d7e71c | Tahoe pinned commit 0d5089a2b4f13239383f135ef8e2db2462a00808; selected locked byte-range rows only |

## Prepared inputs used by the evaluation scripts

Paths below are relative to `GEOPERTURB_PROJECT_ROOT` for the `exp_*.py` scripts and `prepare_splits.py`. Each row lists the main prerequisites for the named workflow.

| Workflow | Prepared files and locations |
| --- | --- |
| Tahoe evaluation | `research_extensions/geoperturb_finish_2026_11/tahoe_external/` contains `subset_lock.json`, `locked_rows.csv` and `selected_delta_p.npy`. The optional strength analysis also reads `condition_scores.csv` there. |
| SciPlex3 evaluation | `research_extensions/geoperturb_finish_2026_11/systematic_extension/sciplex3/` contains `subset_lock.json`, `responses.npy` and `repeat_responses.npy`. Repeat analysis also reads `experimental_units.csv` and `condition_scores.csv`. The budget analysis reads `method_summary.csv`. The directional and gene-panel analysis uses `genes.txt`. Supplementary class analysis uses `condition_scores_annotated.csv`. |
| ILD1 fitting and directional analysis | `data/processed/geoperturb_r/stage5_effects.npz` contains the prepared effects, including `replicate_effects`. `results/geoperturb_r/selection/split.json` contains the locked split. |
| ILD2 amplitude calibration | In addition to the ILD1 effects and split, `research_extensions/geoperturb_finish_2026_11/` contains `e4_protocol.json`, `e4_drug_scores.csv` and `e5_condition_decomposition.csv`. These are inputs to `scripts/exp_e_ild2_calibration.py`. |

The tracked `configs/SPLITS_AND_SEEDS.csv` records the original and five prespecified SciPlex3 budget splits. `scripts/prepare_splits.py` builds the corresponding output copy from the locked SciPlex3 inputs before `scripts/exp_d_split_budget.py` reads it.

## Path conventions for the original scripts

- `src/frozen_round2.py` and `src/transfer_analysis.py` resolve the project root as the parent of `src/`.
- `scripts/exp_e_ild2_calibration.py` and `scripts/exp_f_gene_spectrum.py` import `benchmark` and `frozen_round2`. Run them in the original project layout with `src/geoperturb_r/` available, or set `PYTHONPATH` to the checkout's `src/` directory before invoking the scripts.
- `scripts/systematic_tahoe.py` reads the locked Tahoe files from `scripts/tahoe_external/` and writes under `scripts/systematic_extension/tahoe/`.
- `scripts/systematic_sciplex.py` uses `scripts/systematic_extension/sciplex3/` as its cache and output directory. Rebuilding the cache from upstream data requires the H5AD above and the original `results/state_geometry/embeddings/sciplex3/cell_metadata.csv.gz` and `results/poc_state_v2/genes.txt`, resolved from the parent of the checkout. A prepared cache also requires `subset_lock.json`, `responses.npy` and `repeat_responses.npy` at the script's expected location.
- `scripts/run_e4_e5.py` resolves the data and results directories from the parent of the checkout and imports model code from that project's `src/geoperturb_r/`. In addition to the ILD1 effects and split, it reads `results/geoperturb_r/ild2/ild2_frozen_protocol.json` and the ILD raw H5AD. It writes its intermediate tables alongside the script. Stage `e4_protocol.json`, `e4_drug_scores.csv` and `e5_condition_decomposition.csv` in the calibration input directory listed above to use them with `scripts/exp_e_ild2_calibration.py`.

The figure export works from the prepared Source Data workbooks. The original XLSX builder also depends on archived build specifications and a separate artifact runtime. Use the released workbooks to inspect and export the paper values.

`REPRODUCIBILITY_MANIFEST.csv` and `SOURCE_SCRIPT_PROVENANCE.csv` document the original repository snapshot at commit `9b2ccdf8767169fd265d5464e0116472572f3443`. Their file names and checksums refer to that snapshot.
