# Reproduction commands (PowerShell)

Run from the handoff folder after the public source files are placed at the paths in `RAW_DATA_MANIFEST.md`. The original Tahoe byte-range download and locking scripts live in `04_RUNNABLE_CODE/ORIGINAL`; never reselect the locked test frame from response values.

```powershell
$env:PYTHONPATH = (Resolve-Path '04_RUNNABLE_CODE').Path
python '04_RUNNABLE_CODE/prepare_splits.py'
python '04_RUNNABLE_CODE/exp_a_sources.py'
python '04_RUNNABLE_CODE/exp_b_dose_transfer.py'
python '04_RUNNABLE_CODE/exp_c_repeats.py'
python '04_RUNNABLE_CODE/exp_d_split_budget.py'
python '04_RUNNABLE_CODE/exp_e_ild2_calibration.py'
python '04_RUNNABLE_CODE/exp_f_gene_spectrum.py'
python '04_RUNNABLE_CODE/exp_g_h_optional.py'
python '04_RUNNABLE_CODE/archive_sources.py'
python '04_RUNNABLE_CODE/prepare_workbook_specs.py'
```

The spreadsheet builder uses the bundled `@oai/artifact-tool` Node runtime. On this machine, make a local junction to the bundled package directory, then run:

```powershell
New-Item -ItemType Junction -Path 'node_modules' -Target 'PATH_TO_INSTALLED_ARTIFACT_TOOL_NODE_MODULES'
& 'PATH_TO_NODE_EXECUTABLE' '04_RUNNABLE_CODE/build_workbooks.mjs'
```

Run `python 04_RUNNABLE_CODE/validate_handoff.py` after XLSX generation. The current environment's Python dependencies are listed in `04_RUNNABLE_CODE/requirements.txt`; source-specific original scripts may require additional packages documented there.
