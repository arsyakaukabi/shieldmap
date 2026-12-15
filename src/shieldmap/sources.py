"""Photon sources: radionuclide lines, X-ray beam qualities and single energies.

* Cs-137: 661.657 keV (0.851 per decay); Co-60: 1173.228 keV (0.9985) and 1332.492 keV (0.999826), from ENSDF.
* RQR5, RQR6, RQR8, RQR9 (IEC 61267 radiation qualities, IAEA TRS-457 Table 6.2) at anode angles 10, 12 and 16
  degrees: SpekPy tube spectra whose added aluminium filtration reproduces the standard half-value layer (HVL1).
  Names: ``RQR6`` (12 degrees, the default) or ``RQR6_th16`` for another angle.
* A single energy: ``"661.657 keV"`` or ``energy_keV=661.657``.

The transmission of a polyenergetic source is weighted by air kerma, w_k = phi_k E_k (mu_en/rho)_air(E_k), with
(mu_en/rho)_air from NIST SRD 126 (natural cubic spline in log-log above the Ar K edge).
"""
from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources

import numpy as np
from scipy.interpolate import CubicSpline

DEFAULT_ANODE_ANGLE = 12
XRAY_QUALITIES = ("RQR5", "RQR6", "RQR8", "RQR9")
ANODE_ANGLES = (10, 12, 16)


@dataclass(frozen=True)
class Source:
    name: str
    kind: str                      # "radionuclide" | "xray" | "line"
    energy_keV: np.ndarray         # line energies or quadrature energies
    fluence: np.ndarray            # photons per decay (lines) or relative fluence per quadrature piece

    @property
    def monoenergetic(self) -> bool:
        return self.energy_keV.size == 1

    def weights(self, response: str = "air_kerma", air=None) -> np.ndarray:
        """Detector-weighted fluence: air kerma (default), 'fluence' or 'energy_fluence'."""
        if response == "fluence" or self.monoenergetic:
            return self.fluence.copy()
        if response == "energy_fluence":
            return self.fluence * self.energy_keV
        if response == "air_kerma":
            return self.fluence * self.energy_keV * air_muen_rho(self.energy_keV, air)
        raise ValueError(f"unknown response {response!r}")


@lru_cache(maxsize=1)
def _meta() -> dict:
    with resources.files("shieldmap").joinpath("package_data/sources.json").open("r", encoding="utf-8") as f:
        return json.load(f)["beams"]


@lru_cache(maxsize=1)
def _bins() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    acc: dict[str, list] = {}
    with resources.files("shieldmap").joinpath("package_data/xray_spectra.csv").open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            acc.setdefault(r["spectrum"], []).append((float(r["energy_keV"]), float(r["fluence"])))
    return {k: (np.array([a for a, _ in v]), np.array([b for _, b in v])) for k, v in acc.items()}


def available() -> list[str]:
    """Names of the packaged sources."""
    return ["Cs-137", "Co-60"] + [f"{q}_th{a}" for q in XRAY_QUALITIES for a in ANODE_ANGLES]


def source_info(name: str) -> dict:
    """Metadata of a packaged source (lines, or tube voltage, filtration and half-value layer)."""
    return dict(_meta()[canonical(name)])


def canonical(name: str) -> str:
    n = name.strip().replace(" ", "")
    low = n.lower()
    if low in ("cs-137", "cs137", "137cs"):
        return "Cs-137"
    if low in ("co-60", "co60", "60co"):
        return "Co-60"
    m = re.fullmatch(r"(rqr\d+)(?:_th(\d+))?", low)
    if m:
        q = m.group(1).upper()
        a = int(m.group(2)) if m.group(2) else DEFAULT_ANODE_ANGLE
        if q not in XRAY_QUALITIES or a not in ANODE_ANGLES:
            raise ValueError(f"no packaged spectrum for {name!r}; available: {', '.join(available())}")
        return f"{q}_th{a}"
    raise ValueError(f"unknown source {name!r}; available: {', '.join(available())}, or an energy such as "
                     "'661.657 keV'")


ENERGY_RANGE_KEV = (1.0, 100000.0)       # supported range of shieldmap (the XCOM element files go further)


def parse_energy(text: str) -> float | None:
    """'100 keV', '1.25 MeV', '100' (keV) or '-5 keV' as keV; None if the text is not an energy."""
    m = re.fullmatch(r"\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:e[-+]?\d+)?)\s*(kev|mev)?\s*", text.lower())
    if not m:
        return None
    e = float(m.group(1))
    return e * 1000.0 if m.group(2) == "mev" else e


def check_energy(energy_keV) -> float:
    """The energy as a float in keV, or ValueError if it is not positive or outside the supported range."""
    try:
        e = float(energy_keV)
    except (TypeError, ValueError):
        raise ValueError(f"energy must be a number in keV, got {energy_keV!r}") from None
    if not e > 0:
        raise ValueError(f"energy must be positive, got {e:g} keV")
    lo, hi = ENERGY_RANGE_KEV
    if not lo <= e <= hi:
        raise ValueError(f"energy {e:g} keV is outside the supported range of shieldmap (1 keV to 100 MeV)")
    return e


def get(source: str | None = None, energy_keV: float | None = None) -> Source:
    """A Source from a name ('Cs-137', 'RQR6', 'RQR8_th16', '1 MeV') or a single energy in keV."""
    if (source is None) == (energy_keV is None):
        raise ValueError("give exactly one of source or energy_keV")
    if source is not None and not isinstance(source, str):
        raise TypeError("source must be a string such as 'Cs-137' or '100 keV'; use energy_keV= for a number")
    if source is not None:
        e = parse_energy(source)
        if e is not None:
            energy_keV = e
    if energy_keV is not None:
        e = check_energy(energy_keV)
        return Source(name=f"{e:g} keV", kind="line", energy_keV=np.array([e]), fluence=np.array([1.0]))
    name = canonical(source)
    meta = _meta()[name]
    if meta["kind"] == "radionuclide":
        return Source(name=name, kind="radionuclide", energy_keV=np.array(meta["lines_keV"], dtype=float),
                      fluence=np.array(meta["intensity_per_decay"], dtype=float))
    e, phi = _bins()[name]
    return Source(name=name, kind="xray", energy_keV=e.copy(), fluence=phi.copy())


def air_muen_rho(energy_keV: np.ndarray, air=None) -> np.ndarray:
    """(mu_en/rho)_air (cm2/g); ``air`` = (energy_keV, muen_rho) table, default NIST SRD 126 from the cache."""
    if air is None:
        from shieldmap import nist
        air = nist.air_table()
    e_tab, muen = air
    e = np.asarray(energy_keV, dtype=float)
    if np.any(e < e_tab[0]) or np.any(e > e_tab[-1]):
        raise ValueError("energy outside the air table")
    sp = CubicSpline(np.log(e_tab), np.log(muen), bc_type="natural")
    return np.exp(sp(np.log(e)))
