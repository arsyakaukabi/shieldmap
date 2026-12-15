# shieldmap

shieldmap computes how much of a crystal, by thickness or by mass per area, is needed to bring the narrow-beam
air kerma of a photon source down to a target transmission, from NIST XCOM cross sections. It queries the
published map of 151,655 inorganic crystals from the Materials Project, ranks them for a source and a set of
practical requirements, and gives the price of each requirement: how much more shielding the best crystal that
meets it needs than the best crystal without it. The map comes from version 2.0 of the data record
[https://doi.org/10.5281/zenodo.25225449](https://doi.org/10.5281/zenodo.25225449), downloaded when needed and
checked by SHA-256.

Licence in brief: the attenuation code (`src/shieldmap/xcom.py`) may be used for non-commercial purposes only;
the rest is MIT. See [Licence](#licence).

## Install

Python 3.11, 3.12 or 3.13:

```bash
pip install "shieldmap @ git+https://github.com/arsyakaukabi/shieldmap@v2.0.0"
```

`pip install "shieldmap[build] @ git+..."` adds pymatgen and mp-api for `shieldmap build`.

## Examples

```python
import shieldmap as sm
a = sm.attenuation("BiOF", 9.213, source="Cs-137")
print(f"{a.thickness_cm:.3f} cm, {a.mass_thickness_g_cm2:.2f} g/cm2")
print(sm.price("band_gap>=3.1", source="Cs-137"))
print(sm.frontier(source="RQR6", basis="mass_thickness"))
```

```text
4.662 cm, 42.95 g/cm2
price of band_gap>=3.1 given non_radioactive & lead_free & stable & observed [Cs-137, thickness]: 135 % (Ir 1.987 -> BiOF 4.662 cm)
Ce5AgSn3 (mp-1213880): 0.2814 g/cm2, 0.709 x Pb [RQR6_th12, mass_thickness; non_radioactive & lead_free & stable & observed; 29846 candidates]
```

Requirements are given as strings. A string or a list of strings adds to the practical set; `"none"` starts from
no requirement; a `Requirements` object, for example from `sm.requirements_from([...])`, is used exactly as it is:

```python
print(sm.frontier(source="Cs-137", requirements="band_gap>=3.1"))
print(sm.frontier(source="Cs-137", requirements=sm.requirements_from(["lead_free", "band_gap>=3.1"])))
```

```text
BiOF (mp-23074): 4.662 cm, 1.27 x Pb [Cs-137, thickness; non_radioactive & lead_free & stable & observed & band_gap>=3.1; 5670 candidates]
ThO2 (mp-643): 3.852 cm, 1.05 x Pb [Cs-137, thickness; lead_free & band_gap>=3.1; 12305 candidates]
```

The same from the command line:

```bash
shieldmap attenuation W --density 19.25 --energy 100
shieldmap query --source RQR6 --basis mass_thickness -r "band_gap>=3.1" -n 3
shieldmap price "band_gap>=3.1" --source Co-60
```

```text
material       W (W)
density        19.25 g/cm3
source         100 keV
transmission   0.01 (air kerma, narrow beam)
mu/rho         4.43717 cm2/g
mu             85.4154 1/cm
thickness      0.053915 cm
mass thickness 1.03786 g/cm2
# RQR6_th12, mass_thickness; non_radioactive & lead_free & stable & observed & band_gap>=3.1; 5670 candidates
 rank material_id  formula  mass_thickness_g_cm2  relative_to_pb  density_g_cm3  e_hull_eV_atom  band_gap_eV
    1  mp-1194135 Cs3Er2I9               0.30855         0.77739         4.8137               0       3.1993
    2   mp-570418     YbI2               0.30922         0.77908         6.4875               0       4.0076
    3   mp-669308 Cs3Tm2I9               0.31001         0.78107         4.8382               0       3.2341
price of band_gap>=3.1 given non_radioactive & lead_free & stable & observed [Cs-137, thickness]: 130 % (Ir 3.589 -> HfO2 8.268 cm)
```

`shieldmap <command> --help` lists the options; `--json` gives machine-readable output.

## What it does

| Function | Command | Result |
|---|---|---|
| `attenuation(material, density, source=..., transmission=0.01)` | `shieldmap attenuation` | mu/rho, mu, thickness and mass thickness of a formula or MP ID for a radionuclide, an X-ray quality or a single energy |
| `select(requirements)`, `rank(source, basis, requirements, n)` | `shieldmap query` | the crystals of the map that meet the requirements, ranked |
| `frontier(source, basis, requirements)` | `shieldmap query -n 1` | the crystal with the smallest requirement |
| `price(requirement, given=PRACTICAL, source, basis)` | `shieldmap price` | `q*(with) / q*(without) - 1` and the two frontier crystals |
| `requirements_from([...])` | | a `Requirements` set holding exactly the named requirements |
| `load_crystals()` | | the crystals table as a pandas DataFrame |
| | `shieldmap build` | rebuild the crystals table from Materials Project |

**Sources.** `Cs-137`, `Co-60`, `RQR5`, `RQR6`, `RQR8`, `RQR9` (IEC 61267 qualities at an anode angle of 12
degrees; `RQR6_th10` or `RQR6_th16` for an anode angle of 10 or 16 degrees) or a single energy (`--energy 100`,
`energy_keV=100` or `"100 keV"`). The supported range of shieldmap is 1 keV to 100 MeV; energies outside 20 keV to
10 MeV are computed but are not part of the published map.

**Targets.** For radionuclides and single energies the target is an air-kerma transmission of 0.01
(`--transmission`). For X-ray beams the target is the narrow-beam transmission of a lead sheet for the same beam:
`--pb-target-mm` / `pb_target_mm=` 0.25, 0.35 or 0.50 in `query` and `price` (default 0.35); `attenuation` uses the
same default of 0.35 mm and accepts any thickness or an explicit `--transmission`.

**Requirements.** `practical` (non-radioactive, lead-free, stable, observed), `non_radioactive`, `lead_free`,
`stable`, `observed`, `band_gap>=X` (eV), `abundance>=X` (ppm), `exclude=W,Bi`, `fully_oxidised`,
`icsd_entries>=N`, `no_hydrogen`, `e_hull<=X`, `cubic`. The spellings of the data record are accepted too:
`band_gap>=3.1eV`, `abundance>=1ppm`, `exclude_W`.

* `shieldmap query -r X` adds X to the practical set; `-r none` or `--no-practical` removes the practical set, so
  that only the `-r` requirements apply. The header line shows the set that was applied.
* In Python, `select`, `rank` and `frontier` do the same: a string or a list of strings adds to `PRACTICAL`, and a
  list that holds `"none"` starts from no requirement. A `Requirements` object (`PRACTICAL`, `NONE` or
  `requirements_from([...])`) is used exactly as it is.
* `shieldmap price X` prices X given the practical set; `--given` (Python: `given=`) replaces that set as a whole.

**Density.** Thickness uses each crystal's measured-density point by default (`--density mp` for the Materials
Project density). On the mass-thickness basis at 800 keV and above, hydrogen-containing crystals are excluded by
default (`--hydrogen auto`), as in the published map.

## Terms

Definitions as in `DATA_DICTIONARY.md` of the data record:

* **requirement q**: the mass thickness (g/cm2), the areal mass a slab needs to reach the target, or the thickness
  (cm), the mass thickness divided by the density.
* **basis**: which of the two is ranked, `thickness` or `mass_thickness`.
* **frontier**: the crystal with the smallest requirement among the crystals of a set that are not flagged as
  artefacts (likely database artefacts: theoretical entries more than 0.1 eV/atom above the hull, densities
  above 1.05 x 22.65 g/cm3, ICSD-matched entries more than 0.3 eV/atom above the hull).
* **q\***: the requirement of the frontier crystal.
* **price**: `q*(S and R) / q*(S) - 1` for a requirement R and a reference set S; both sets are otherwise
  identical, and a price of 0 means that the frontier crystal of S already meets R.
* **stable**: energy above the convex hull of at most 0.05 eV/atom (not only crystals on the hull).
* **observed**: at least one ICSD match, i.e. not flagged theoretical by the Materials Project.
* **x Pb** (`relative_to_pb`): the crystal's thickness or mass thickness divided by that of lead (11.34 g/cm3)
  for the same source and target: 3.685 cm for Cs-137 and 6.942 cm for Co-60 at T = 0.01; for X-ray beams the
  lead sheet that defines the target (0.35 mm by default).
* **measured-density point**: a measured density where one was matched to the entry, otherwise the Materials
  Project density corrected by the median DFT density bias of comparable crystals.
* **selected polymorph**: one entry per formula, the lowest-energy entry with an ICSD match, or the lowest-energy
  entry where none has one.

## Data

* **NIST XCOM and SRD 126.** Element cross sections (XCOM database version 1.5, `XCOM.tar.gz`, as used by the
  program XCOM 3.1) and the air energy-absorption table (SRD 126) are NIST Standard Reference Data and are not
  redistributed. shieldmap downloads them from NIST when they are needed, shows the NIST terms, checks the SHA-256
  of the files used for the map, and keeps them in the user cache.
* **The map.** `shieldmap_crystals.parquet` (74 MB) is downloaded from version 2.0 of the data record
  ([https://doi.org/10.5281/zenodo.25225449](https://doi.org/10.5281/zenodo.25225449)), the version this release
  is pinned to, and checked against the pinned SHA-256. If that download fails, shieldmap looks through the
  versions of the record (all versions:
  [https://doi.org/10.5281/zenodo.23430619](https://doi.org/10.5281/zenodo.23430619)) for a file with the same
  SHA-256, so later data versions do not change the numbers of this release. Set `SHIELDMAP_DATA_DIR`, or pass
  `data_dir=` / `--data-dir`, to use a local copy.
* **Cache.** Downloads are kept in `%LOCALAPPDATA%\shieldmap\Cache` on Windows, `~/Library/Caches/shieldmap` on
  macOS and `$XDG_CACHE_HOME/shieldmap` (default `~/.cache/shieldmap`) on Linux; `SHIELDMAP_CACHE_DIR` changes it.
  The NIST download prints the path it uses.
* **Bundled.** Element masses and flags, the RQR spectra (SpekPy), the radionuclide lines (ENSDF) and the
  density-model cells are in `src/shieldmap/package_data/`.

## Rebuilding the crystals table

```bash
export MP_API_KEY=...            # Materials Project API key
shieldmap build --out mymap --compare
```

`build` queries the Materials Project summary endpoint (or reads saved documents with `--mp-json`), keeps the
eligible entries (density of at least 1.0 g/cm3, defined energy above the hull, no noble gas), and computes every
column of the crystals table with the XCOM port. Measured densities and element abundances are carried over from
the published table. `--compare` reports the largest difference to the published table per column. On an
AMD Ryzen 5 7500F with 16 GB RAM (Windows 11, Python 3.12) the full build from saved documents takes
about 10.5 minutes (629 s, one process); the download from the Materials Project adds about 2 minutes. The test suite runs `build` on 110
saved documents.

## Tests

```bash
git clone https://github.com/arsyakaukabi/shieldmap && cd shieldmap
pip install ".[test,build]"
pytest
```

The default run needs no network and no credentials: it uses a 131-row extract of the crystals table and
synthetic NIST stand-ins. `SHIELDMAP_NETWORK_TESTS=1` adds the tests that download the NIST data;
`SHIELDMAP_DATA_DIR=<folder with the data record>` adds the regression tests that compare every price, frontier
and thickness quoted in the article with the full table.

## Sources

- Materials Project, database release 2026.04.13 (CC BY 4.0): Jain et al., *APL Mater.* 1, 011002 (2013),
  [https://doi.org/10.1063/1.4812323](https://doi.org/10.1063/1.4812323).
- NIST XCOM (Standard Reference Database 8), database version 1.5, program XCOM 3.1: Berger et al. (2010),
  [https://doi.org/10.18434/T48G6X](https://doi.org/10.18434/T48G6X).
- NIST Standard Reference Database 126: Hubbell and Seltzer (2004),
  [https://doi.org/10.18434/T4D01F](https://doi.org/10.18434/T4D01F).
- Crystallography Open Database (measured densities in the map): Gražulis et al., *J. Appl. Cryst.* 42, 726
  (2009), [https://doi.org/10.1107/S0021889809016690](https://doi.org/10.1107/S0021889809016690).
- ENSDF (NNDC, Brookhaven National Laboratory): Browne and Tuli, *Nucl. Data Sheets* 114, 1849 (2013) and 108,
  2173 (2007).
- IEC 61267 qualities as tabulated in IAEA Technical Reports Series No. 457 (2007), Table 6.2.
- SpekPy 2.5.4: Poludniowski et al., *Med. Phys.* 48, 3630 (2021),
  [https://doi.org/10.1002/mp.14945](https://doi.org/10.1002/mp.14945).
- pymatgen: Ong et al., *Comput. Mater. Sci.* 68, 314 (2013),
  [https://doi.org/10.1016/j.commatsci.2012.10.028](https://doi.org/10.1016/j.commatsci.2012.10.028).
- Crustal abundances: CRC Handbook of Chemistry and Physics, 95th ed., as distributed with mendeleev 1.3.0,
  [https://doi.org/10.5281/zenodo.5233823](https://doi.org/10.5281/zenodo.5233823).

This software uses data from the Materials Project, licensed under CC BY 4.0; entries were filtered and
transformed and ICSD collection codes removed. Photon cross sections come from NIST Standard Reference
Database 8 (XCOM) and air energy-absorption coefficients from NIST Standard Reference Database 126; NIST is the
source of these data, which are not redistributed here. Measured structures come from the Crystallography Open
Database; we acknowledge the original authors of the structural data. Decay data come from ENSDF (National
Nuclear Data Center, Brookhaven National Laboratory). Diagnostic radiation qualities follow IEC 61267 with
half-value layers from IAEA TRS-457; the IAEA is acknowledged as the source.

## How to cite

Cite this version of the software, shieldmap 2.0.0,
[https://doi.org/10.5281/zenodo.25225453](https://doi.org/10.5281/zenodo.25225453) (all versions:
[https://doi.org/10.5281/zenodo.23430636](https://doi.org/10.5281/zenodo.23430636)), and the data record it reads,
version 2.0, [https://doi.org/10.5281/zenodo.25225449](https://doi.org/10.5281/zenodo.25225449) (all versions:
[https://doi.org/10.5281/zenodo.23430619](https://doi.org/10.5281/zenodo.23430619)); `CITATION.cff` has the
details.

## Licence

The attenuation code, `src/shieldmap/xcom.py`, which ports the evaluation of NIST's XCOM.f and is used by every
attenuation result, may be used for non-commercial purposes only (`LICENSES/LicenseRef-XCOM-NonCommercial.txt`,
`NOTICE`). The rest of the code is MIT (`LICENSE`); the SPDX expression of the package is
`MIT AND LicenseRef-XCOM-NonCommercial`. Bundled data in `src/shieldmap/package_data/` and the test fixtures:
CC BY 4.0 (`LICENSE-data`), with the attributions above.
