# Changelog

## 2.0.0 (2026-12-15)

shieldmap is now an installable package with a small API and a command-line tool. The paper-reproduction
repository of version 1.0 is kept unchanged under the tag `v1.0` and in the software record
https://doi.org/10.5281/zenodo.23430637.

### Added

- `pip install` package for Python 3.11 to 3.13 with the `shieldmap` command (`attenuation`, `query`, `price`,
  `build`).
- Python API: `attenuation`, `mu_rho`, `load_crystals`, `select`, `rank`, `frontier`, `price`, `Requirements`,
  `PRACTICAL`.
- Attenuation of any formula or Materials Project ID for Cs-137, Co-60, the RQR5/6/8/9 X-ray qualities (anode
  angles 10, 12 and 16 degrees) and single energies, from a port of the NIST XCOM program.
- NIST XCOM and SRD 126 data downloaded from NIST when needed, with the NIST terms shown, a SHA-256 check and a
  local cache.
- The crystals table read from the data record (concept DOI https://doi.org/10.5281/zenodo.23430619) with a
  pinned SHA-256 and a local cache; `SHIELDMAP_DATA_DIR` or `data_dir=` for a local copy.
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
