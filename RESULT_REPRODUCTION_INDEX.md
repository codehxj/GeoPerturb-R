# Result-to-script index

| Evidence | Script | Frozen output |
|---|---|---|
| ILD1 source-anchored fit and baselines | `src/frozen_round2.py`, `src/benchmark.py` | historical FIG02/FIG03 |
| ILD2 E4/E5 | `scripts/run_e4_e5.py`, `scripts/exp_e_ild2_calibration.py` | FIG04 and EXP-E |
| Tahoe and SciPlex3 core | `scripts/systematic_tahoe.py`, `scripts/systematic_sciplex.py` | FIG05/FIG06 |
| Source and dose | `scripts/exp_a_sources.py`, `scripts/exp_b_dose_transfer.py` | EXP-A/B |
| Repeat and split budgets | `scripts/exp_c_repeats.py`, `scripts/exp_d_split_budget.py` | EXP-C/D |
| Rank, genes, strength and class | `scripts/exp_f_gene_spectrum.py`, `scripts/exp_g_h_optional.py` | EXP-F/G/H |

The frozen result workbooks are in the internal handoff. The manuscript selected panel extracts and panel mapping live separately under `paper/ncs_2026/revision_v2_problem_driven/source_data`. No new experiment was run for this release preparation.
