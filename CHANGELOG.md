# Changelog

## 2.0.0 (2026-12-15)

shieldmap is now an installable package with a small API and a command-line tool. The paper-reproduction
repository of version 1.0 is kept unchanged under the tag `v1.0` and in the software record
https://doi.org/10.5281/zenodo.23430637.

### Added

- `pip install` package for Python 3.11 to 3.13 with the `shieldmap` command (`attenuation`, `query`, `price`,
  `build`).
- Python API: `attenuation`, `mu_rho`, `load_crystals`, `select`, `rank`, `frontier`, `price`, `Requirements`,
  `PRACTICAL`, `NONE`, `requirements_from`. `select`, `rank` and `frontier` take a `Requirements` object (used as
  it is) or a string or list of strings, which add to the practical set (`"none"` starts from no requirement), as
  `shieldmap query -r` does; `--no-practical` or `-r none` removes the practical set on the command line.
- Requirements as spelled in the data record (`band_gap>=3.1eV`, `abundance>=1ppm`, `exclude_W`) and `cubic`;
  element symbols in `exclude=` are checked.
- Attenuation of any formula or Materials Project ID for Cs-137, Co-60, the RQR5/6/8/9 X-ray qualities (anode
  angles 10, 12 and 16 degrees) and single energies, from a port of the NIST XCOM program. For X-ray beams the
  default target is the transmission of 0.35 mm of lead, as in `query` and `price`; the option is
  `--pb-target-mm` / `pb_target_mm` in every command.
- Input checks with plain messages: density greater than 0 (numeric strings accepted), energies between 1 keV and
  100 MeV, a string `source`, `n` of at least 1, a damaged table file, and an empty result of `query`.
- NIST XCOM and SRD 126 data downloaded from NIST when needed, with the NIST terms shown, a SHA-256 check and a
  local cache.
- The crystals table read from version 2.0 of the data record (https://doi.org/10.5281/zenodo.25225449) with a
  pinned SHA-256 and a local cache; if that fails, from any version of the record
  (https://doi.org/10.5281/zenodo.23430619) holding a file with the same SHA-256. `SHIELDMAP_DATA_DIR` or
  `data_dir=` for a local copy.
- Licence metadata as the SPDX expression `MIT AND LicenseRef-XCOM-NonCommercial`: `src/shieldmap/xcom.py` may be
  used for non-commercial purposes only (`LICENSES/LicenseRef-XCOM-NonCommercial.txt`).
- `shieldmap build`: rebuilds the crystals table from the Materials Project.
- Tests: unit tests, a build test on 110 saved documents, and regression tests that reproduce every price,
  frontier, thickness and density quoted in the article from the full table.
- Continuous integration on Linux, Windows and macOS without network access or credentials.

### Removed

- The paper pipeline (stage modules, Monte Carlo helpers, figure and table scripts), the shipped derived
  tables, the manuscript sources and the reproduction guide. They remain in version 1.0; the tables the article
  quotes are in the data record.

### Unchanged

- The map and its numbers: the package returns the published values (tests/test_regression.py,
  tests/test_published_tables.py).
