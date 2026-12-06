# Local reproduction commands

```powershell
$env:GEOPERTURB_PROJECT_ROOT = 'PATH_TO_PROJECT_CHECKOUT'
$env:GEOPERTURB_OUTPUT_ROOT = 'PATH_TO_NEW_OUTPUT_DIRECTORY'
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/prepare_splits.py
python scripts/exp_a_sources.py
python scripts/exp_b_dose_transfer.py
python scripts/exp_c_repeats.py
python scripts/exp_d_split_budget.py
python scripts/exp_e_ild2_calibration.py
python scripts/exp_f_gene_spectrum.py
python scripts/exp_g_h_optional.py
python scripts/export_source_data_csv.py --source-data-dir PATH_TO_EXTRACTED_SOURCE_DATA --output-dir PATH_TO_NEW_CSV_OUTPUT
```

The EXP analysis commands require the licensed/official inputs at the paths documented in `docs/RAW_DATA_MANIFEST.md`. The CSV export only requires the separate selected Source Data workbooks and changes no values. Original source preparation commands and provenance are in `docs/RUN_COMMANDS.md`. Do not rerun into the frozen handoff. The original `build_workbooks.mjs` requires its archival build specs and the bundled artifact runtime, which are retained internally, not bundled here.
