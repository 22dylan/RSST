# Representative Storm Selection Tool (RSST)

A desktop GUI application for clustering coastal storm water-elevation time series and selecting representative storm events along with their relative probabilities.

## Repository Structure

```text
.
├── docs/
│   └── ERDC-CHL CHETN-VIII-10.pdf
├── examples/
│   ├── CHS-NA/
│   └── CHS-SA/
├── packaging/
│   ├── build.py
│   └── storm_selection_gui32.spec
├── src/
│   ├── data_dependencies/
│   │   ├── CHS-SA_TS_Sim0_Post0_ST_Stat_ProbMass.csv
│   │   └── NACCS_TS_Sim0_Post0_ST_Stat_SRR.h5
│   └── storm_selection_gui.py
├── .python-version
├── pyproject.toml
└── uv.lock
```

## Overview of `src/`

### `src/storm_selection_gui.py`

A Tkinter and Matplotlib GUI application (`Representative Storm Selection Tool`) that runs the storm selection workflow in stages:

1. **Data Loading (`loading_data`)**
   - Reads `Water Elevation` time series, recording intervals (`h5_dt_reader`), and HDF5 metadata (`Save Point ID`, `Project`, `Storm Type`) from an input `.h5` file.
   - Optionally subsets storms using a user-supplied `.csv` list, filters out non-finite peaks and invalid values (`< -100`), and optionally converts elevations from meters to feet.

2. **Preprocessing & Alignment (`organizing_data`)**
   - Optionally applies a 3-point moving average (`movingaverage`).
   - Aligns all storm hydrographs at their peak elevation (within the inner 80% of the record) by padding with `NaN` values.

3. **Peak-Elevation Binning (`create_bins`, `create_bins_kde`)**
   - Assigns storms into clusters using either:
     - Manual comma-delimited limits entered in the GUI,
     - Limits loaded from a `.csv` file (with units in row 1), or
     - Automated Kernel Density Estimation (`create_bins_kde`) controlled by a cluster-density slider.

4. **Sub-Clustering & Representative Selection (`k_means`)**
   - Filters candidate storms per cluster (middle 60% peak range when a cluster has >= 10 storms and removes incomplete hydrographs).
   - Evaluates whether a cluster should be split into 1 or 2 sub-clusters (e.g., short vs. long duration) via KDE on normalized hydrograph widths (`diff_points_elv`, `num_rep_storms2`).
   - Prompts the user to review or override the number of sub-clusters (`select_num_storms`).
   - Selects the storm nearest to each sub-cluster's k-means centroid (`do_kdtree`) using peak, horizontal width, and vertical profile features.

5. **Interactive Review, Probabilities & Export (`plotting_interactive`)**
   - Displays all storms in each cluster/sub-cluster with a slider to inspect and optionally override the selected representative storm.
   - Calculates relative probabilities (`calc_prob`):
     - `Tropical_Synthetic` + `USACE_NACCS`: reads `Storm Relative Probabilities - 2` from `NACCS_TS_Sim0_Post0_ST_Stat_SRR.h5`.
     - `Tropical_Synthetic` + `CHS-SA`: computes `Probability Mass` (`load_chs_sa_prob`) from the CHS-SA CSV dependencies. . 
     - `Extratropical_Historical`: reports the count of storms represented per sub-cluster.
   - Writes two output files to the chosen output directory:
     - `Selection_Summary_<StormType>.csv`
     - `Selection_Clusters_<StormType>.csv`
  - Note that the relative probabilities for synthetic tropical storms - both NACCS and CHS-SA - have units of "storms / year". This is in alignment with how the data is provided from the CHS library. One can get relative storm probabilities by normaziling these values by their sum.  

### `src/data_dependencies/`

Lookup files required for probability calculations:
- `NACCS_TS_Sim0_Post0_ST_Stat_SRR.h5`
- `CHS-SA_TS_Sim0_Post0_ST_Stat_ProbMass.csv`

When running from source, these are loaded from `src/data_dependencies/`. When packaged with PyInstaller, they are resolved from the bundled `sys._MEIPASS/data_dependencies/` directory.

## Setting up the `uv` environment

1. **Install `uv`** (if not already installed):
   - **Windows (PowerShell):**
     ```powershell
     powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
     ```
   - **macOS / Linux:**
     ```bash
     curl -LsSf https://astral.sh/uv/install.sh | sh
     ```

2. **Create the virtual environment and install locked dependencies:**
   From the repository root, run:
   ```bash
   uv sync
   ```
   `uv` automatically uses Python `3.11.13` (pinned in `.python-version`) and installs the locked dependency versions specified in `pyproject.toml` and `uv.lock` (`h5py`, `matplotlib`, `numpy`, `pandas`, `scikit-learn`, `scipy`, and `pyinstaller`).

   > **Note (Tcl/Tk compatibility):** `.python-version` is intentionally pinned to `3.11.13` because `matplotlib==3.7.1` requires **Tcl/Tk 8.6**. Newer `uv`-managed Python `3.11` builds (such as `3.11.15`) bundle **Tcl/Tk 9.0** and fail on launch with `ImportError: Failed to load Tcl_SetVar`. If you encounter this error with an existing `.venv`, delete `.venv` and re-run `uv sync` to recreate it with Python `3.11.13`. On Linux, if using a system Python instead of `uv`'s managed Python, ensure Tk support (`python3-tk`) is installed.

3. **Run the application from source:**
   ```bash
   uv run python src/storm_selection_gui.py
   ```

## Compiling / Packaging an Executable

The project includes a PyInstaller spec file at `packaging/storm_selection_gui32.spec` that bundles `src/storm_selection_gui.py` and the `src/data_dependencies/` folder into a standalone executable named `RepresentativeStormSelectionTool`.

1. Ensure the environment is synced:
   ```bash
   uv sync
   ```

2. Build the executable (can be run from any directory inside the repo):
   ```bash
   uv run python packaging/build.py
   ```
   - When prompted, choose whether to also create a `.zip` archive containing the executable and `src/` (defaults to `No`).
   - *(Uses a temporary build directory that is automatically cleaned up after the build completes, avoiding `build/` and `dist/` folders in the repository.)*

3. Locate the build outputs:
   - The output binary is written to `packaging/RepresentativeStormSelectionTool.exe` (on Windows) or `packaging/RepresentativeStormSelectionTool` (on macOS/Linux).
   - If you opted to create the `.zip` archive, it is written to `packaging/RepresentativeStormSelectionTool.zip` with a top-level `RepresentativeStormSelectionTool/` folder containing the executable and `src/`.

## Examples & Additional Documentation

- The RSST user manual / technical note is available in `docs/ERDC-CHL CHETN-VIII-10.pdf`.
- Sample HDF5 time series, storm lists, and cluster limit CSVs are provided under `examples/CHS-NA/` and `examples/CHS-SA/`.
