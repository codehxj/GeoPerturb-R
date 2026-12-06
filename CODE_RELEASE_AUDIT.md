# Code release audit

This is a local Git repository candidate; no remote, commit, tag or public release was created. The candidate tag is documented in `TAG_CANDIDATE.txt`. No license is asserted.

## File-level provenance

`SOURCE_SCRIPT_PROVENANCE.csv` records candidate paths, original project-relative paths, SHA256 values and whether a file is identical or adapted. The two adapted files are `scripts/handoff_common.py` (configurable project/output roots) and `docs/RUN_COMMANDS.md` (private workstation path removed). All other selected research scripts are copied unchanged.

## Coverage and limits

The actual fit, source scaling, comparators, ILD2 assessment and geometry helpers are in `src/` and `scripts/`; `RESULT_REPRODUCTION_INDEX.md` links scripts to figures/tables. All synthetic numerical tests pass without large data. Full biological reruns require the original public resources at documented versions and may have data access/licence terms. The candidate does not bundle 100M cells, H5AD files or large predictions. The original workbook builder requires internal build specs and bundled artifact runtime and is not standalone in this release; the publication-facing selected workbooks are supplied separately. No credentials or private absolute paths were detected in source code or docs after path sanitization. The author must review rights and run an external clean-checkout reproduction before release.
