"""Narrow-beam attenuation of one material.

mu/rho of a compound follows the mixture rule, mu/rho = sum_i w_i (mu/rho)_i, with element values from NIST XCOM
(coherent scattering included by default). For a source with several energies the transmission is weighted by air
kerma, T(x) = sum_k w_k exp(-mu_k x) / sum_k w_k, and the thickness for the target transmission is solved exactly
(mu is never averaged). Build-up from scattered photons is not included: the values are narrow-beam values.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np

from shieldmap import elements, sources, transmission as _tr
from shieldmap.xcom import XcomTable

PB_DENSITY = 11.34
REFERENCE_PB_MM = 0.35                   # X-ray beams: default target = transmission of 0.35 mm Pb, as in the map
XTOL_REL = 1e-10
_MPID = re.compile(r"^(mp|mvc)-\d+$")
_default_table: XcomTable | None = None


def _table(xcom: XcomTable | None) -> XcomTable:
    global _default_table
    if xcom is not None:
        return xcom
    if _default_table is None:
        _default_table = XcomTable()
    return _default_table


@dataclass(frozen=True)
class Attenuation:
    material: str
    formula: str
    density_g_cm3: float | None
    source: str
    transmission: float
    coherent: bool
    mu_rho_cm2_g: float | None         # single energies only
    mu_cm: float | None                # single energies with a density only
    thickness_cm: float | None         # None without a density
    mass_thickness_g_cm2: float
    pb_target_mm: float | None = None  # target = transmission of this lead thickness (X-ray beams by default)

    def as_dict(self) -> dict:
        return dict(self.__dict__)

    def __str__(self) -> str:
        target = "air kerma, narrow beam"
        if self.pb_target_mm is not None:
            target += f"; that of {self.pb_target_mm:g} mm Pb"
        lines = [f"material       {self.material} ({self.formula})",
                 f"density        {_fmt(self.density_g_cm3, 'g/cm3')}",
                 f"source         {self.source}",
                 f"transmission   {self.transmission:.6g} ({target})"]
        if self.mu_rho_cm2_g is not None:
            lines.append(f"mu/rho         {self.mu_rho_cm2_g:.6g} cm2/g")
            lines.append(f"mu             {_fmt(self.mu_cm, '1/cm')}")
        lines.append(f"thickness      {_fmt(self.thickness_cm, 'cm')}")
        lines.append(f"mass thickness {self.mass_thickness_g_cm2:.6g} g/cm2")
        return "\n".join(lines)


def _fmt(v, unit):
    return "n/a" if v is None else f"{v:.6g} {unit}"


def mu_rho(formula: str, energy_keV, coherent: bool = True, xcom: XcomTable | None = None) -> np.ndarray:
    """Mass attenuation coefficient (cm2/g) of a formula at one or more energies (keV)."""
    w = elements.mass_fractions(formula)
    return _table(xcom).compound_mu_rho(w, energy_keV, coherent)


def attenuation(material: str, density: float | None = None, *, source: str | None = None,
                energy_keV: float | None = None, transmission: float | None = None,
                pb_target_mm: float | None = None, coherent: bool = True, density_basis: str = "point",
                data_dir=None, xcom: XcomTable | None = None, air=None, match_lead_mm: float | None = None
                ) -> Attenuation:
    """Narrow-beam attenuation of a material for a source or a single energy.

    material       chemical formula ('Bi2O3') or Materials Project ID ('mp-23074'); for an ID the formula and the
                   density come from the crystals table (density_basis 'point': measured-density point, or 'mp')
    density        g/cm3, a positive number; without it only mu/rho and the mass thickness are given
    source         'Cs-137', 'Co-60', 'RQR5' ... 'RQR9' (12 degree anode; 'RQR6_th16' for the anode angle of
                   16 degrees) or an energy such as '100 keV'
    energy_keV     a single energy (a number, keV) instead of a source
    transmission   target transmitted fraction of air kerma; default 0.01 for radionuclides and single energies
    pb_target_mm   instead of transmission: the transmission of this thickness of lead (11.34 g/cm3) for the same
                   beam; default 0.35 for the X-ray beams, as in query() and price()
    """
    if match_lead_mm is not None:             # name used by shieldmap 2.0.0; kept as an alias
        if pb_target_mm is not None:
            raise ValueError("give pb_target_mm or match_lead_mm, not both")
        pb_target_mm = match_lead_mm
    if transmission is not None and pb_target_mm is not None:
        raise ValueError("give transmission or pb_target_mm, not both")
    if not isinstance(material, str) or not material.strip():
        raise ValueError("material must be a chemical formula such as 'Bi2O3' or a Materials Project ID")
    if density_basis not in ("point", "mp"):
        raise ValueError("density_basis must be 'point' or 'mp'")
    density = check_density(density)
    if pb_target_mm is not None:
        pb_target_mm = float(pb_target_mm)
        if not (math.isfinite(pb_target_mm) and pb_target_mm > 0):
            raise ValueError("pb_target_mm must be a positive thickness in mm")
    formula = material
    if _MPID.match(material.strip()):
        from shieldmap.data import load_crystals
        df = load_crystals(data_dir, columns=["material_id", "formula_reduced", "density_mp_g_cm3",
                                              "density_point_g_cm3"])
        row = df[df["material_id"] == material.strip()]
        if row.empty:
            raise ValueError(f"{material} is not in the crystals table")
        formula = str(row["formula_reduced"].iloc[0])
        if density is None:
            col = {"point": "density_point_g_cm3", "mp": "density_mp_g_cm3"}[density_basis]
            density = float(row[col].iloc[0])
    src = sources.get(source, energy_keV)
    w = elements.mass_fractions(formula)
    tab = _table(xcom)
    mr = tab.compound_mu_rho(w, src.energy_keV, coherent)
    weights = src.weights("air_kerma", air=air)
    if transmission is None and pb_target_mm is None:
        if src.kind == "xray":
            pb_target_mm = REFERENCE_PB_MM
        else:
            transmission = 0.01
    if pb_target_mm is not None:
        mu_pb = tab.mu_rho(82, src.energy_keV, coherent) * PB_DENSITY
        transmission = float(np.exp(_tr.log_transmission(mu_pb[None, :], weights,
                                                         np.array([pb_target_mm / 10.0]))[0]))
    transmission = float(transmission)
    if not 0 < transmission < 1:
        raise ValueError("transmission must be between 0 and 1")
    if src.monoenergetic:
        mass = math.log(1.0 / transmission) / float(mr[0])
    else:
        # solve in mass thickness (mu/rho as 'mu' at unit density): independent of the density
        mass = float(_tr.solve_thickness(mr[None, :], weights, transmission, XTOL_REL)[0])
    thick = mass / density if density else None
    mono = src.monoenergetic
    return Attenuation(material=material, formula=formula, density_g_cm3=density, source=src.name,
                       transmission=transmission, coherent=coherent,
                       mu_rho_cm2_g=float(mr[0]) if mono else None,
                       mu_cm=float(mr[0]) * density if (mono and density) else None,
                       thickness_cm=thick, mass_thickness_g_cm2=mass, pb_target_mm=pb_target_mm)


def check_density(density) -> float | None:
    """None, or the density as a positive float in g/cm3 (numeric strings such as '8.9' are accepted)."""
    if density is None:
        return None
    if isinstance(density, bool):
        raise TypeError("density must be a number in g/cm3")
    try:
        d = float(density)
    except (TypeError, ValueError):
        raise ValueError(f"density must be a number in g/cm3, got {density!r}") from None
    if not (math.isfinite(d) and d > 0):
        raise ValueError(f"density must be a positive number in g/cm3, got {density!r}")
    return d
