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

    def as_dict(self) -> dict:
        return dict(self.__dict__)

    def __str__(self) -> str:
        lines = [f"material       {self.material} ({self.formula})",
                 f"density        {_fmt(self.density_g_cm3, 'g/cm3')}",
                 f"source         {self.source}",
                 f"transmission   {self.transmission:.6g} (air kerma, narrow beam)"]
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
                energy_keV: float | None = None, transmission: float = 0.01, match_lead_mm: float | None = None,
                coherent: bool = True, density_basis: str = "point", data_dir=None,
                xcom: XcomTable | None = None, air=None) -> Attenuation:
    """Narrow-beam attenuation of a material for a source or a single energy.

    material       chemical formula ('Bi2O3') or Materials Project ID ('mp-23074'); for an ID the formula and the
                   density come from the crystals table (density_basis 'point': measured-density point, or 'mp')
    density        g/cm3; without it only mu/rho and the mass thickness are given
    source         'Cs-137', 'Co-60', 'RQR5' ... 'RQR9' (12 degree anode; 'RQR6_th16' for another angle) or '100 keV'
    energy_keV     a single energy instead of a source
    transmission   target transmitted fraction of air kerma (default 0.01)
    match_lead_mm  instead of transmission: the transmission of this thickness of lead (11.34 g/cm3)
    """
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
    if match_lead_mm is not None:
        mu_pb = tab.mu_rho(82, src.energy_keV, coherent) * PB_DENSITY
        transmission = float(np.exp(_tr.log_transmission(mu_pb[None, :], weights,
                                                         np.array([match_lead_mm / 10.0]))[0]))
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
                       thickness_cm=thick, mass_thickness_g_cm2=mass)
