# GeoPerturb-R code release candidate

Local candidate only. No public repository, DOI, or license is asserted. The package copies the actual historical fitting and final-handoff analysis scripts; it does not include large third-party matrices, frozen prediction arrays or all archival workbooks.

The numerical handoff, data accessions, exact identities and figure source data are described in `DATA_PROVENANCE.md` and `RESULT_REPRODUCTION_INDEX.md`. Set `GEOPERTURB_PROJECT_ROOT` to the project checkout and `GEOPERTURB_OUTPUT_ROOT` to a fresh writable output directory before rerunning EXP-A--H. Never direct a rerun into the frozen handoff. The original `src` scripts expect the project layout documented in `docs/RAW_DATA_MANIFEST.md`. The `scripts` programs retain their original analysis logic; only the copied `handoff_common.py` has environment-configurable root and output paths.

Run the small synthetic identity checks with `python -m unittest discover -s tests -v`. See `RUN_COMMANDS.md` for environment setup. Author review is required before any public release.
