# GeoPerturb-R

Analysis code accompanying *Linking correction capacity to predictive gain in cross-context drug responses*.

GeoPerturb-R predicts a drug's gene-expression response in a recipient cellular context when its response has been measured in a source context. It starts from a scaled version of that measurement and learns a correction from other drugs profiled in both contexts. The repository includes the transfer models, residual-space diagnostics and analysis scripts used for ILD1/ILD2, Tahoe-100M and SciPlex3.

- [How GeoPerturb-R works](#how-geoperturb-r-works)
- [Reported results](#reported-results)
- [Installation and synthetic example](#install-and-check-the-code)
- [Inputs for paper analyses](#prepare-inputs-for-the-paper-analyses)
- [Figure-to-script index and source-data export](#run-an-analysis-or-inspect-figure-source-data)
- [Repository layout](#repository-layout)

## How GeoPerturb-R works

1. **Source scaling.** Fit a recipient-specific scalar $s$ on paired training responses. For a query with measured source response $x$, the baseline is $s x$.
2. **Residual Ridge.** Fit a regularized map to the training residuals $y-sx$. The correction $c(x)$ lies in the row space of those residuals. The fitted prediction is $s x+c(x)$. Development drugs select the regularization and the correction amplitude in the unweighted fit. Evaluation drug identities are held out from model fitting and selection.
3. **Residual-space diagnostics.** Use coverage and signed utilization to quantify how much baseline residual energy the training residual space represents and how much the fitted correction reduces error.
4. **Directional analysis.** In the training residual SVD basis, a component with correction coefficient $a_j$ and recipient residual coefficient $m_j$ contributes $2m_j a_j-a_j^2$ to the reduction in squared error. Nested projections reveal how adding directions changes the gain of a fixed fit. The paper also evaluates separate low-rank fits with regularization tuned on development data for each candidate rank.
5. **Cross-arm calibration.** For ILD2, keep the ILD1 correction $c_0(x)$ fixed and estimate a single multiplier $\gamma\in[0,1]$ from paired ILD2 calibration drugs. The prediction becomes $s x+\gamma c_0(x)$. Within each fold, the calibration and evaluation panels use disjoint drug identities.

### Coverage, utilization and relative gain

After revealing a held-out recipient response $y$, let $e=y-sx$ and let $P$ project onto the numerical row space of the training residuals. For positive denominators, coverage $C$ and signed utilization $U$ satisfy

```math
C=\frac{\lVert Pe\rVert^2}{\lVert e\rVert^2},\qquad
U=1-\frac{\lVert Pe-c(x)\rVert^2}{\lVert Pe\rVert^2},\qquad
CU=\frac{\lVert e\rVert^2-\lVert e-c(x)\rVert^2}{\lVert e\rVert^2}.
```

The product $CU$ gives the relative MSE gain over source scaling. Negative utilization means the correction increases error within the projected space. For grouped evaluations, sum the relevant energies over conditions before forming each ratio.

## Reported results

| Evaluation | Reported result |
| --- | --- |
| ILD1 within-arm | GeoPerturb-R reduced MSE by 10.19% relative to source scaling and improved 80 of 88 conditions across 11 held-out drugs. |
| Tahoe-100M | Unweighted GeoPerturb-R achieved MSE 0.000777 across 360 held-out conditions. Source scaling and direct Ridge achieved 0.001687 and 0.001110, respectively. |
| SciPlex3 | GeoPerturb-R achieved MSE 0.003574 and direct Ridge achieved 0.003569 across 405 held-out conditions. The source-scaling MSE was 0.005162. |
| Directional analysis | All 19 recipient contexts had at least one direction with negative mean gain. In SciPlex3, 246 of 315 directions had negative mean gain and accounted for 3.35% of total absolute directional gain. |
| ILD2 cross-arm calibration | With four calibration drugs per fold in the five-fold evaluation, MSE decreased from 0.025276 to 0.024658, versus 0.024596 for source scaling. Calibration removed 90.8% of the frozen predictor's excess error over source scaling. |

## Install and check the code

Clone the repository and use Python 3.11, the version used for the paper analysis. The two numerical tests use synthetic arrays and require no dataset downloads.

```bash
git clone https://github.com/codehxj/GeoPerturb-R.git
cd GeoPerturb-R
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` in Bash or `.\.venv\Scripts\Activate.ps1` in PowerShell, then install dependencies and run the tests from the checkout.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

The tests check the residual-space identity and the effect of bounded amplitude calibration. [Numerical tests](tests/test_geometry.py)

### Fit a correction on synthetic responses

To try the actual correction fit, run the following Python example from the repository root. Rows represent drugs and columns represent genes. The example fits on paired training effects, selects hyperparameters using separate development effects and scores held-out effects. Recipient test responses are used for diagnostics after predictions are made.

```python
import os
from pathlib import Path

import numpy as np

os.environ.setdefault("GEOPERTURB_PROJECT_ROOT", str(Path.cwd()))
from scripts.handoff_common import fit_candidates, geometry, orthobasis

rng = np.random.default_rng(13)
X = rng.normal(size=(24, 16))
Y = 0.8 * X + 0.7 * np.roll(X, 1, axis=1)
fit = fit_candidates(X[:12], Y[:12], X[12:18], Y[12:18], X[18:])
_, basis = orthobasis(fit["residual"])
stats = geometry(Y[18:], X[18:], fit["scale"], fit["correction"], basis)
for key in ("coverage", "utilization", "relative_gain"):
    print(key, stats[key].mean())
```

| Diagnostic | Approximate mean |
| --- | ---: |
| Coverage | 0.7980 |
| Utilization | 0.9998 |
| Relative MSE gain | 0.7979 |

The example prints the mean of each diagnostic across the six test drugs. The product identity applies per drug before averaging. To obtain a pooled diagnostic, use the returned `residual_energy`, `in_space_energy` and `gain` arrays and form ratios of their sums.

## Prepare inputs for the paper analyses

| Analysis | Upstream resource |
| --- | --- |
| ILD1 and ILD2 | [NCBI GEO GSE306429](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE306429) |
| Tahoe-100M | [Arc Institute PIE preprocessed responses at the pinned revision](https://huggingface.co/datasets/arcinstitute/PIE_tahoe100m/tree/0d5089a2b4f13239383f135ef8e2db2462a00808/preprocessed) |
| SciPlex3 | [NCBI GEO GSE139944](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE139944) and [scPerturb](https://www.sanderlab.org/scPerturb/) |

The [input manifest](docs/RAW_DATA_MANIFEST.md) lists the expected files and their paths. The release contains code and configuration records. Paper reruns also require the prepared response matrices, locked subsets and intermediate files identified in the manifest. Use the accompanying analysis input bundle when available. Downloading the upstream resources alone leaves additional preparation steps. The tracked `configs/SPLITS_AND_SEEDS.csv` contains the original and five prespecified SciPlex3 budget splits.

Set `GEOPERTURB_PROJECT_ROOT` to the directory containing the expected input layout and `GEOPERTURB_OUTPUT_ROOT` to a fresh writable output directory. Run the scripts from the code checkout. Replace the example paths with the paths on your machine.

**PowerShell**

```powershell
$env:GEOPERTURB_PROJECT_ROOT = 'C:\path\to\analysis-input-root'
$env:GEOPERTURB_OUTPUT_ROOT = 'C:\path\to\new-output-directory'
```

**Bash**

```bash
export GEOPERTURB_PROJECT_ROOT=/path/to/analysis-input-root
export GEOPERTURB_OUTPUT_ROOT=/path/to/new-output-directory
```

## Run an analysis or inspect figure source data

With the corresponding inputs in place, run the command for the analysis you want to inspect. The `exp_*.py` scripts listed below write under `$GEOPERTURB_OUTPUT_ROOT/03_NUMERIC_DATA`. Table entries identify relevant scripts and outputs rather than complete figure-building pipelines.

| Paper result | Command or script | Representative output |
| --- | --- | --- |
| Fig. 1 residual-space identities | `python -m unittest discover -s tests -v` | Synthetic numerical checks |
| Fig. 2 cross-resource performance | `src/frozen_round2.py`, `scripts/systematic_tahoe.py`, `scripts/systematic_sciplex.py` | Per-condition metrics and benchmark summaries |
| Fig. 3 source availability and dose transfer | `python scripts/exp_a_sources.py` and `python scripts/exp_b_dose_transfer.py` | `EXP_A/by_source_count.csv`, `EXP_B/by_dose_recipient.csv` |
| Fig. 3 SciPlex3 drug budgets | `python scripts/prepare_splits.py` followed by `python scripts/exp_d_split_budget.py` | `EXP_D/by_split_budget.csv` |
| Figs. 4–5 directional spectra and gene panels | `python scripts/exp_f_gene_spectrum.py` | `EXP_F/spectrum_by_component.csv`, `EXP_F/gene_panel_summary.csv` |
| Fig. 5 repeat sensitivity | `python scripts/exp_c_repeats.py` | `EXP_C/by_repeat_mode.csv` |
| Fig. 6 cross-arm analysis and scalar calibration | `scripts/run_e4_e5.py` produces intermediate tables, then `python scripts/exp_e_ild2_calibration.py` uses the prepared inputs | `EXP_E/by_seed_budget.csv`, `EXP_E/by_drug.csv` |
| Supplementary strength and class analyses | `python scripts/exp_g_h_optional.py` | `EXP_G/by_source_strength.csv`, `EXP_H/all_classes.csv` |

The Fig. 2 scripts and `scripts/run_e4_e5.py` retain their original project-relative paths. Use the path notes in the input manifest before running these scripts. The `GEOPERTURB_*` variables apply to the scripts that load `scripts/handoff_common.py`.

### Export figure source data

To inspect the values behind the paper figures, extract the separate Source Data package. The exporter expects the five `FIG02_source_data.xlsx` through `FIG06_source_data.xlsx` workbooks directly inside the supplied directory. It writes one CSV per worksheet, using the workbook and sheet name in the output filename.

```bash
python scripts/export_source_data_csv.py --source-data-dir /path/to/extracted/source-data --output-dir ./output/source-data-csv
```

The exporter reads the existing workbook values. It requires only the five workbooks and can run independently of the paper analyses.

## Repository layout

| Location | Contents |
| --- | --- |
| [`src/`](src/) | Original transfer, benchmark and frozen-predictor scripts. |
| [`scripts/`](scripts/) | Dataset-specific analysis entry points, [shared fit and geometry code](scripts/handoff_common.py) and the figure source-data exporter. |
| [`tests/`](tests/) | Synthetic tests for numerical identities and calibration. |
| [`configs/`](configs/) | Drug splits, fixed seeds and records linking experiments to numerical outputs. |
| [`docs/RAW_DATA_MANIFEST.md`](docs/RAW_DATA_MANIFEST.md) | Upstream sources, input paths, checksums and legacy script layout. |
