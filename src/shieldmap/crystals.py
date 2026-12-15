"""Query the map of crystals: select by requirements, rank, frontier and the price of a requirement.

Terms
  crystal            one Materials Project entry of the map (one row of the crystals table)
  requirement        a condition a crystal must meet (lead-free, non-radioactive, stable, observed, band gap,
                     crustal abundance, element exclusions, ...); see :class:`Requirements`
  q                  the narrow-beam requirement of a crystal for a source: the thickness (cm) or the mass
                     thickness (g/cm2) that transmits the target fraction of air kerma
  frontier           the crystal with the smallest q in a set; by default the artefact-screened frontier, i.e.
                     the best crystal after removing database entries flagged as likely artefacts (theoretical
                     with e_hull > 0.1 eV/atom, density above 1.05 x 22.65 g/cm3, or ICSD-matched with
                     e_hull > 0.3 eV/atom)
  price              P = q*(with the requirement) / q*(without it) - 1, both sets otherwise identical
                     ("given the rest of the set"); 0 means the frontier crystal already meets the requirement
Thickness uses the measured-density point of each crystal by default (measured density where a measurement was
matched, else the median measured-to-calculated density ratio of comparable crystals); mass thickness does not
depend on density.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, fields, replace

import numpy as np
import pandas as pd

from shieldmap import sources as _sources
from shieldmap.data import load_crystals

PB_DENSITY = 11.34                       # g/cm3, the lead sheet of the Pb-relative values
PB_THICKNESS_T001_CM = {"Cs-137": 3.685115074324983, "Co-60": 6.941676802566447}
REFERENCE_PB_MM = 0.35                   # X-ray beams: target = transmission of 0.35 mm Pb (reference beam)
XRAY_PB_TARGETS_MM = (0.25, 0.35, 0.50)
HYDROGEN_RULE_KEV = 800.0                # mass basis at or above this energy: hydrogen-containing crystals excluded
POLYMORPHS = {"selected": "selected_polymorph", "lowest_energy": "lowest_energy_polymorph", "all": None}


# ------------------------------------------------------------------------------------------------- requirements
@dataclass(frozen=True)
class Requirements:
    """A set of requirements; every field left at its default imposes nothing."""
    non_radioactive: bool = False        # no element without a stable isotope (Tc, Pm, Z >= 84)
    lead_free: bool = False              # no Pb
    stable: bool = False                 # energy above the convex hull <= max_e_hull
    observed: bool = False               # matched to an ICSD structure (Materials Project 'theoretical' = False)
    min_band_gap_eV: float | None = None         # band gap (GGA/GGA+U) >= value
    min_abundance_ppm: float | None = None       # least abundant element's crustal abundance >= value
    exclude_elements: tuple[str, ...] = ()       # none of these elements
    fully_oxidised: bool = False         # anions only O and F; other elements in positive states, charge-balanced
    min_icsd_entries: int | None = None  # at least this many ICSD entries matched
    exclude_hydrogen: bool = False       # no H
    cubic: bool = False                  # crystal_system == 'Cubic'
    max_e_hull: float = 0.05             # eV/atom, threshold of 'stable'

    def active(self) -> list[str]:
        out = []
        for f in fields(self):
            v = getattr(self, f.name)
            if f.name == "max_e_hull":
                continue
            if v not in (False, None, ()):
                out.append(_req_text(f.name, v, self))
        return out

    def __str__(self) -> str:
        a = self.active()
        return " & ".join(a) if a else "(no requirement)"

    def mask(self, df: pd.DataFrame) -> np.ndarray:
        m = np.ones(len(df), dtype=bool)
        if self.non_radioactive:
            m &= ~df["contains_radioactive"].to_numpy(bool)
        if self.lead_free:
            m &= ~df["contains_pb"].to_numpy(bool)
        if self.stable:
            m &= df["energy_above_hull_eV_atom"].to_numpy(float) <= self.max_e_hull
        if self.observed:
            m &= ~df["theoretical"].to_numpy(bool)
        if self.min_band_gap_eV is not None:
            m &= np.nan_to_num(df["band_gap_eV"].to_numpy(float), nan=-np.inf) >= self.min_band_gap_eV
        if self.min_abundance_ppm is not None:
            m &= np.nan_to_num(df["min_crustal_abundance_ppm"].to_numpy(float), nan=-np.inf) >= self.min_abundance_ppm
        for el in self.exclude_elements:
            m &= ~_contains(df, el)
        if self.fully_oxidised:
            m &= df["fully_oxidised"].to_numpy(bool)
        if self.min_icsd_entries is not None:
            m &= df["n_icsd_entries"].to_numpy(int) >= self.min_icsd_entries
        if self.exclude_hydrogen:
            m &= ~df["contains_hydrogen"].to_numpy(bool)
        if self.cubic:
            if "crystal_system" not in df.columns:
                raise ValueError("requirement 'cubic' needs the crystal_system column, which this table lacks")
            m &= (df["crystal_system"].astype(str).str.capitalize() == "Cubic").to_numpy(bool)
        return m


def _req_text(name: str, v, r: Requirements) -> str:
    if name == "stable":
        return "stable" if r.max_e_hull == 0.05 else f"e_hull<={r.max_e_hull:g}"
    if name == "min_band_gap_eV":
        return f"band_gap>={v:g}"
    if name == "min_abundance_ppm":
        return f"abundance>={v:g}"
    if name == "min_icsd_entries":
        return f"icsd_entries>={v}"
    if name == "exclude_elements":
        return "exclude=" + ",".join(v)
    if name == "exclude_hydrogen":
        return "no_hydrogen"
    return name


PRACTICAL = Requirements(non_radioactive=True, lead_free=True, stable=True, observed=True)
"""The practical set: non-radioactive, lead-free, stable (e_hull <= 0.05 eV/atom) and observed."""

NONE = Requirements()


ACCEPTED_FORMS = ("non_radioactive, lead_free, stable, observed, band_gap>=X (eV), abundance>=X (ppm), "
                  "exclude=W,Bi, fully_oxidised, icsd_entries>=N, no_hydrogen, e_hull<=X, cubic; the data-record "
                  "spellings band_gap>=3.1eV, abundance>=1ppm and exclude_W are accepted too")
_NUM = r"(\d+(?:\.\d*)?|\.\d+)"


def parse_requirement(text: str) -> dict:
    """One requirement as Requirements field values: 'lead_free', 'band_gap>=3.1', 'abundance>=1', 'exclude=W',
    'icsd_entries>=3', 'e_hull<=0.1', 'non_radioactive', 'stable', 'observed', 'fully_oxidised', 'no_hydrogen',
    'cubic'. The spellings of the data record ('band_gap>=3.1eV', 'abundance>=1ppm', 'exclude_W') are accepted."""
    if not isinstance(text, str):
        raise TypeError(f"a requirement is a string such as 'band_gap>=3.1', got {type(text).__name__}")
    t = text.strip().replace(" ", "").lower()
    simple = {"non_radioactive": "non_radioactive", "lead_free": "lead_free", "stable": "stable",
              "observed": "observed", "fully_oxidised": "fully_oxidised", "fully_oxidized": "fully_oxidised",
              "no_hydrogen": "exclude_hydrogen", "exclude_hydrogen": "exclude_hydrogen", "cubic": "cubic"}
    if t in simple:
        return {simple[t]: True}
    if t in ("practical", "none"):
        raise ValueError(f"{text.strip()!r} is a set, not a single requirement; price its parts (non_radioactive, "
                         "lead_free, stable, observed) or use it as the given set (--given / given=)")
    m = re.fullmatch(rf"band_gap>={_NUM}(?:ev)?", t)
    if m:
        return {"min_band_gap_eV": float(m.group(1))}
    m = re.fullmatch(rf"abundance>={_NUM}(?:ppm)?", t)
    if m:
        return {"min_abundance_ppm": float(m.group(1))}
    m = re.fullmatch(r"icsd_entries>=(\d+)", t)
    if m:
        return {"min_icsd_entries": int(m.group(1))}
    m = re.fullmatch(rf"e_hull<={_NUM}(?:ev(?:/atom)?)?", t)
    if m:
        return {"stable": True, "max_e_hull": float(m.group(1))}
    m = re.fullmatch(r"exclude(?:=|_)([a-z,]+)", text.strip().replace(" ", ""), flags=re.IGNORECASE)
    if m:
        return {"exclude_elements": _element_symbols(m.group(1), text)}
    raise ValueError(f"cannot read requirement {text!r}; accepted: {ACCEPTED_FORMS}")


def _element_symbols(text: str, original: str) -> tuple[str, ...]:
    from shieldmap import elements
    known = set(elements.symbols())
    out = []
    for e in text.split(","):
        if not e:
            continue
        s = e.capitalize()
        if s not in known:
            raise ValueError(f"unknown element symbol {e!r} in requirement {original!r}")
        out.append(s)
    if not out:
        raise ValueError(f"no element given in requirement {original!r}")
    return tuple(out)


def requirements_from(items) -> Requirements:
    """Exactly the set named by a list of requirement strings ('practical' adds the practical set; 'none' adds
    nothing). A single string is read as a list of one."""
    if isinstance(items, str):
        items = [items]
    r = NONE
    for it in items:
        if not isinstance(it, str):
            raise TypeError(f"a requirement is a string such as 'band_gap>=3.1', got {type(it).__name__}")
        key = it.strip().lower()
        if key == "practical":
            r = _union(r, PRACTICAL)
        elif key == "none":
            continue
        else:
            r = _add(r, parse_requirement(it))
    return r


def as_requirements(requirements) -> Requirements:
    """The set used by select, rank and frontier.

    A Requirements object (PRACTICAL, NONE, requirements_from([...])) is used as it is. A string or a list of
    strings adds to the practical set, as ``shieldmap query -r`` does; include 'none' to start from no requirement
    instead ('none' alone: every crystal).
    """
    if isinstance(requirements, Requirements):
        return requirements
    if isinstance(requirements, str):
        requirements = [requirements]
    if isinstance(requirements, (list, tuple)):
        items = list(requirements)
        if any(not isinstance(i, str) for i in items):
            raise TypeError("requirements must be a Requirements object, a string or a list of strings")
        if any(i.strip().lower() == "none" for i in items):
            return requirements_from(items)
        return _union(PRACTICAL, requirements_from(items))
    raise TypeError("requirements must be a Requirements object, a string or a list of strings, "
                    f"not {type(requirements).__name__}")


def as_given(given) -> Requirements:
    """The given set of price(): a Requirements object, or exactly the set named by a string or list of strings."""
    if isinstance(given, Requirements):
        return given
    if isinstance(given, (str, list, tuple)):
        return requirements_from(given)
    raise TypeError(f"given must be a Requirements object, a string or a list of strings, not {type(given).__name__}")


def _add(r: Requirements, kv: dict) -> Requirements:
    kv = dict(kv)
    if "exclude_elements" in kv:
        kv["exclude_elements"] = tuple(dict.fromkeys(r.exclude_elements + tuple(kv["exclude_elements"])))
    return replace(r, **kv)


def _remove(r: Requirements, kv: dict) -> Requirements:
    out = {}
    for k, v in kv.items():
        if k == "exclude_elements":
            out[k] = tuple(e for e in r.exclude_elements if e not in v)
        elif k == "max_e_hull":
            continue
        else:
            out[k] = Requirements.__dataclass_fields__[k].default
    return replace(r, **out)


def _union(a: Requirements, b: Requirements) -> Requirements:
    kv = {f.name: getattr(b, f.name) for f in fields(b)
          if getattr(b, f.name) != Requirements.__dataclass_fields__[f.name].default}
    return _add(a, kv)


def _contains(df: pd.DataFrame, element: str) -> np.ndarray:
    return df["elements"].str.contains(rf"(?:^| ){re.escape(element)}(?: |$)", regex=True).to_numpy(bool)


# ------------------------------------------------------------------------------------------------- requirement q
@dataclass(frozen=True)
class Column:
    source: str                 # canonical source name or 'E keV'
    basis: str                  # 'thickness' | 'mass_thickness'
    transmission: float
    pb_target_mm: float | None
    min_energy_keV: float
    unit: str


def _xray_tag(name: str, pb_mm: float) -> str:
    q, th = name.split("_th")
    return f"{q.lower()}_{th}deg_pb{pb_mm:.2f}mm".replace(".", "")


def _ekey(e: float) -> str:
    return f"{e:.6f}".rstrip("0").rstrip(".").replace(".", "_") + "keV"


def requirement_values(df: pd.DataFrame, source: str | None = None, basis: str = "thickness", *,
                       energy_keV: float | None = None, transmission: float = 0.01,
                       pb_target_mm: float | None = None, density: str = "point") -> tuple[np.ndarray, Column]:
    """q of every row of ``df`` (cm or g/cm2) for a source and basis, read from the crystals table.

    Radionuclides: transmission 0.01 (Cs-137, a single line, scales to any transmission). X-ray beams: the target
    is the transmission of ``pb_target_mm`` of lead (0.25, 0.35 or 0.50 mm; default 0.35 mm), as in the map.
    Single energies: any transmission; mu/rho is read from the table at its standard energies and otherwise computed
    with XCOM from the formula. density: 'point' (measured-density point, default) or 'mp' (Materials Project).
    """
    if basis not in ("thickness", "mass_thickness"):
        raise ValueError("basis must be 'thickness' or 'mass_thickness'")
    if density not in ("point", "mp"):
        raise ValueError("density must be 'point' or 'mp'")
    if not 0 < transmission < 1:
        raise ValueError("transmission must be between 0 and 1")
    src = _sources.get(source, energy_keV) if (source is not None or energy_keV is not None) else None
    if src is None:
        raise ValueError("give a source or an energy")
    rho = df["density_point_g_cm3" if density == "point" else "density_mp_g_cm3"].to_numpy(float)
    unit = "cm" if basis == "thickness" else "g/cm2"
    if src.kind == "line":
        e = float(src.energy_keV[0])
        col = f"mu_rho_{_ekey(e)}_cm2_g"
        mr = df[col].to_numpy(np.float64) if col in df.columns else _mu_rho_from_formula(df, e)
        mass = math.log(1.0 / transmission) / mr
        q = mass if basis == "mass_thickness" else mass / rho
        return q, Column(src.name, basis, transmission, None, e, unit)
    if src.kind == "radionuclide":
        tag = "cs137" if src.name == "Cs-137" else "co60"
        scale = 1.0
        if not math.isclose(transmission, 0.01, rel_tol=1e-12):
            if src.name != "Cs-137":
                raise ValueError("the crystals table holds Co-60 at transmission 0.01 only; use attenuation() for "
                                 "single materials at other transmissions")
            scale = math.log(1.0 / transmission) / math.log(100.0)
        if basis == "mass_thickness":
            q = df[f"mass_thickness_{tag}_g_cm2"].to_numpy(np.float64)
        elif density == "point":
            q = df[f"thickness_{tag}_cm"].to_numpy(np.float64)
        else:
            q = df[f"mass_thickness_{tag}_g_cm2"].to_numpy(np.float64) / rho
        return q * scale, Column(src.name, basis, transmission, None, float(src.energy_keV.min()), unit)
    # X-ray beam
    pb = REFERENCE_PB_MM if pb_target_mm is None else float(pb_target_mm)
    if not any(math.isclose(pb, t) for t in XRAY_PB_TARGETS_MM):
        raise ValueError("X-ray targets in the crystals table: transmission of 0.25, 0.35 or 0.50 mm Pb")
    tag = _xray_tag(src.name, pb)
    if basis == "thickness" and density == "point" and f"thickness_{tag}_cm" in df.columns:
        q = df[f"thickness_{tag}_cm"].to_numpy(np.float64)
    else:
        q = df[f"mass_thickness_{tag}_g_cm2"].to_numpy(np.float64)
        if basis == "thickness":
            q = q / rho
    return q, Column(src.name, basis, float("nan"), pb, float(src.energy_keV.min()), unit)


def _mu_rho_from_formula(df: pd.DataFrame, e_keV: float) -> np.ndarray:
    from shieldmap import elements, xcom
    tab = xcom.XcomTable()
    el_mr = np.zeros(elements.Z_MAX)
    zs = set()
    comps = [elements.parse_formula(f) for f in df["formula_reduced"]]
    for c in comps:
        zs.update(elements.atomic_number(s) for s in c)
    for z in zs:
        el_mr[z - 1] = tab.mu_rho(z, [e_keV])[0]
    out = np.empty(len(comps))
    for i, c in enumerate(comps):
        w = elements.mass_fractions(c)
        out[i] = float(w @ el_mr)
    return out


def _hydrogen_rule(col: Column, basis: str, exclude_hydrogen) -> bool:
    if exclude_hydrogen == "auto":
        return basis == "mass_thickness" and col.min_energy_keV >= HYDROGEN_RULE_KEV
    return bool(exclude_hydrogen)


# ------------------------------------------------------------------------------------------------- select / rank
def select(requirements=PRACTICAL, *, polymorphs: str = "selected", artefact_screened: bool = True,
           df: pd.DataFrame | None = None, data_dir=None) -> pd.DataFrame:
    """Crystals that meet the requirements.

    requirements: a Requirements object (used as it is), or a string or list of strings that add to the practical
    set (include 'none' to start from no requirement); see :func:`as_requirements`.
    polymorphs: 'selected' (one entry per composition: the lowest-energy ICSD-matched entry, else the lowest-energy
    entry; the map's rule), 'lowest_energy' (the lowest-energy entry per composition) or 'all'.
    """
    requirements = as_requirements(requirements)
    df = load_crystals(data_dir) if df is None else df
    return df[_mask(df, requirements, polymorphs, artefact_screened)]


def _mask(df, requirements, polymorphs, artefact_screened) -> np.ndarray:
    if polymorphs not in POLYMORPHS:
        raise ValueError(f"polymorphs must be one of {', '.join(POLYMORPHS)}")
    m = requirements.mask(df)
    if POLYMORPHS[polymorphs]:
        m &= df[POLYMORPHS[polymorphs]].to_numpy(bool)
    if artefact_screened:
        m &= ~df["artefact"].to_numpy(bool)
    return m


def pb_reference(col: Column, df: pd.DataFrame | None = None) -> float:
    """Thickness (cm) or mass thickness (g/cm2) of lead (11.34 g/cm3) for the same source and target."""
    if col.pb_target_mm is not None:
        x = col.pb_target_mm / 10.0
    elif col.source in PB_THICKNESS_T001_CM and math.isclose(col.transmission, 0.01):
        x = PB_THICKNESS_T001_CM[col.source]
    elif col.source == "Cs-137":
        x = PB_THICKNESS_T001_CM["Cs-137"] * math.log(1 / col.transmission) / math.log(100.0)
    elif col.source.endswith(" keV"):
        e = col.min_energy_keV
        key = f"mu_rho_{_ekey(e)}_cm2_g"
        if df is not None and key in df.columns:
            pb_rows = df[df["formula_reduced"] == "Pb"]
            mr = float(pb_rows[key].iloc[0]) if len(pb_rows) else None
        else:
            mr = None
        if mr is None:
            from shieldmap import xcom
            mr = float(xcom.XcomTable().mu_rho(82, [e])[0])
        x = math.log(1 / col.transmission) / (mr * PB_DENSITY)
    else:
        return float("nan")
    return x if col.basis == "thickness" else x * PB_DENSITY


def rank(source: str | None = None, basis: str = "thickness", requirements=PRACTICAL, *,
         energy_keV: float | None = None, n: int = 10, transmission: float = 0.01, pb_target_mm: float | None = None,
         density: str = "point", polymorphs: str = "selected", artefact_screened: bool = True,
         exclude_hydrogen="auto", data_dir=None, df: pd.DataFrame | None = None) -> pd.DataFrame:
    """The n best crystals meeting the requirements, with q and q relative to lead.

    requirements: a Requirements object (used as it is), or a string or list of strings that add to the practical
    set (include 'none' to start from no requirement); see :func:`as_requirements`.
    """
    requirements = as_requirements(requirements)
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError(f"n must be a whole number of at least 1, got {n!r}")
    df = load_crystals(data_dir) if df is None else df
    q, col = requirement_values(df, source, basis, energy_keV=energy_keV, transmission=transmission,
                                pb_target_mm=pb_target_mm, density=density)
    req = replace(requirements, exclude_hydrogen=True) if _hydrogen_rule(col, basis, exclude_hydrogen) \
        else requirements
    m = _mask(df, req, polymorphs, artefact_screened) & np.isfinite(q)
    idx = np.flatnonzero(m)
    order = idx[np.argsort(q[idx], kind="stable")[:n]]
    pb = pb_reference(col, df)
    out = pd.DataFrame({
        "rank": np.arange(1, order.size + 1),
        "material_id": df["material_id"].to_numpy()[order],
        "formula": df["formula"].to_numpy()[order],
        f"{basis}_{col.unit.replace('/', '_')}": q[order],
        "relative_to_pb": q[order] / pb,
        "density_g_cm3": df["density_point_g_cm3" if density == "point" else "density_mp_g_cm3"].to_numpy()[order],
        "e_hull_eV_atom": df["energy_above_hull_eV_atom"].to_numpy()[order],
        "band_gap_eV": df["band_gap_eV"].to_numpy()[order],
    })
    out.attrs.update({"source": col.source, "basis": basis, "requirements": str(req), "n_candidates": int(m.sum()),
                      "unit": col.unit})
    return out


# ------------------------------------------------------------------------------------------------- frontier / price
@dataclass(frozen=True)
class Frontier:
    source: str
    basis: str
    requirements: str
    material_id: str
    formula: str
    value: float              # q* in cm (thickness) or g/cm2 (mass thickness)
    unit: str
    relative_to_pb: float
    n_candidates: int

    def __str__(self) -> str:
        return (f"{self.formula} ({self.material_id}): {self.value:.4g} {self.unit}, {self.relative_to_pb:.3g} x Pb "
                f"[{self.source}, {self.basis}; {self.requirements}; {self.n_candidates} candidates]")


def frontier(source: str | None = None, basis: str = "thickness", requirements=PRACTICAL, *,
             energy_keV: float | None = None, transmission: float = 0.01, pb_target_mm: float | None = None,
             density: str = "point", polymorphs: str = "selected", artefact_screened: bool = True,
             exclude_hydrogen="auto", data_dir=None, df: pd.DataFrame | None = None) -> Frontier:
    """The frontier crystal (smallest q) of the crystals meeting the requirements.

    requirements: a Requirements object (used as it is), or a string or list of strings that add to the practical
    set (include 'none' to start from no requirement); see :func:`as_requirements`.
    exclude_hydrogen='auto' applies the map's rule: on the mass-thickness basis at 0.8 MeV and above (Co-60),
    hydrogen-containing crystals are excluded, because there hydrogen-rich entries such as the liquid NH3.H2O
    set the frontier.
    """
    r = rank(source, basis, requirements, energy_keV=energy_keV, n=1, transmission=transmission,
             pb_target_mm=pb_target_mm, density=density, polymorphs=polymorphs, artefact_screened=artefact_screened,
             exclude_hydrogen=exclude_hydrogen, data_dir=data_dir, df=df)
    if r.empty:
        raise ValueError(f"no crystal meets {r.attrs['requirements']}")
    row = r.iloc[0]
    return Frontier(source=r.attrs["source"], basis=basis, requirements=r.attrs["requirements"],
                    material_id=str(row["material_id"]), formula=str(row["formula"]), value=float(row.iloc[3]),
                    unit=r.attrs["unit"], relative_to_pb=float(row["relative_to_pb"]),
                    n_candidates=r.attrs["n_candidates"])


@dataclass(frozen=True)
class Price:
    requirement: str
    given: str
    source: str
    basis: str
    price: float              # q*(with) / q*(without) - 1
    with_requirement: Frontier
    without_requirement: Frontier

    @property
    def increment(self) -> float:
        """q*(with) - q*(without), in the unit of the basis."""
        return self.with_requirement.value - self.without_requirement.value

    def __str__(self) -> str:
        w, wo = self.with_requirement, self.without_requirement
        return (f"price of {self.requirement} given {self.given} [{self.source}, {self.basis}]: "
                f"{100 * self.price:.3g} % ({wo.formula} {wo.value:.4g} -> {w.formula} {w.value:.4g} {w.unit})")


def price(requirement: str, given=PRACTICAL, source: str | None = None, basis: str = "thickness", *,
          energy_keV: float | None = None, transmission: float = 0.01, pb_target_mm: float | None = None,
          density: str = "point", polymorphs: str = "selected", artefact_screened: bool = True,
          exclude_hydrogen="auto", data_dir=None, df: pd.DataFrame | None = None) -> Price:
    """Price of one requirement given the rest of a set: q*(given with it) / q*(given without it) - 1.

    For a requirement that is part of ``given`` (e.g. 'lead_free' in PRACTICAL) this is the drop-one price; for one
    that is not (e.g. 'band_gap>=3.1') it is the price of adding it to ``given``. ``given`` is the whole set: a
    Requirements object, or a string or list of strings read with :func:`requirements_from`.
    """
    given = as_given(given)
    kv = parse_requirement(requirement)
    with_r = _add(given, kv)
    without_r = _remove(with_r, kv)
    df = load_crystals(data_dir) if df is None else df
    kw = dict(energy_keV=energy_keV, transmission=transmission, pb_target_mm=pb_target_mm, density=density,
              polymorphs=polymorphs, artefact_screened=artefact_screened, exclude_hydrogen=exclude_hydrogen, df=df)
    fw = frontier(source, basis, with_r, **kw)
    fo = frontier(source, basis, without_r, **kw)
    given_text = str(_remove(given, kv))
    return Price(requirement=_req_label(kv), given=given_text, source=fw.source,
                 basis=basis, price=fw.value / fo.value - 1.0, with_requirement=fw, without_requirement=fo)


def _req_label(kv: dict) -> str:
    r = _add(NONE, kv)
    return str(r)
