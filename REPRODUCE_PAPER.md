# Reproduce paper calculations from pinned inputs

This is a **candidate**, not a released repository or a claim that complete raw-data reruns were executed in this revision. See `README.md`, `RUN_COMMANDS.md`, `RESULT_REPRODUCTION_INDEX.md` and `docs/RAW_DATA_MANIFEST.md` for the archived script/config/figure relation and prerequisites. Run scripts with paths supplied by configuration or CLI; do not embed a local `F:` path.

| Paper object | Candidate scripts | Input/config | Current verification |
|---|---|---|---|
| Fig. 1, SI proofs | `tests/test_geometry.py`, `src/transfer_analysis.py` | Synthetic algebra | Tests run in this handoff |
| Fig. 2 cross-resource performance | `src/benchmark.py`, `scripts/systematic_tahoe.py`, `scripts/systematic_sciplex.py` | Frozen splits in `configs/SPLITS_AND_SEEDS.csv` and raw matrices | Static provenance only; full data rerun not executed |
| Fig. 3 budgets and sources | `scripts/exp_a_sources.py`, `scripts/exp_d_split_budget.py` | Same split/config; Tahoe selection seeds | Static provenance only |
| Fig. 4 capacity | `scripts/exp_f_gene_spectrum.py`, `src/transfer_analysis.py` | Saved training residuals and targets | Static provenance only |
| Fig. 5 repeats/functional | `scripts/exp_c_repeats.py`, `scripts/exp_g_h_optional.py` | SciPlex3 treatment/control metadata | Static provenance only |
| Fig. 6 ILD2 adaptation | `scripts/run_e4_e5.py`, `scripts/exp_e_ild2_calibration.py` | ILD1 frozen fit and ILD2 response rows | Static provenance only |
| Source Data export | `scripts/export_source_data_csv.py`, `scripts/validate_handoff.py` | Figure data workbooks and frozen handoff | Synthetic/export check as logged |

The frozen paper values can be independently read from `../02_FIGURE_WORKSPACE/` and the read-only 2026-11-19 archive. The code candidate does not itself contain all large source matrices. No GitHub URL or data DOI is assigned by this handoff.
