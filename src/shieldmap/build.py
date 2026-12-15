"""Regenerate the crystals table from primary sources: ``shieldmap build``.

Steps
 1. Materials Project: every non-deprecated entry of the summary collection through the official API (mp-api,
    key in the environment variable MP_API_KEY), or a saved snapshot (``--mp-json``, JSON lines, optionally gzip).
 2. Eligibility: density >= 1.0 g/cm3, a defined energy above the hull, no noble gas.
 3. Polymorph flags per reduced formula: lowest-energy entry (ties: lowest ID number) and selected polymorph
    (lowest-energy ICSD-matched entry, else the lowest-energy entry).
 4. Requirement flags: lead, radioactive elements (no stable isotope), hydrogen, stability (e_hull <= 0.05 eV/atom),
    observed (ICSD-matched), fully oxidised (pymatgen oxidation states), artefact screening.
 5. Crustal abundance of the least abundant element, from per-element abundances carried over from the reference
    crystals table (its single-element entries).
 6. Measured-density point: carried over by material ID from the reference table where a measured density was
    matched; otherwise the median measured-to-calculated density ratio of the calibration cell (packaged), capped
    at the densest measured element (22.65 g/cm3).
 7. mu/rho at the standard energies (NIST XCOM, mixture rule, coherent scattering included) and the narrow-beam
    requirement for Cs-137 and Co-60 (transmission 0.01) and the 36 X-ray settings (RQR5/6/8/9 x anode 10/12/16 deg
    x the transmission of 0.25/0.35/0.50 mm Pb), air-kerma weighted, solved exactly.

Run time for the full set (about 152 000 entries) on one desktop core: the MP download takes a few minutes, the
requirement solving most of the time (see README, "Rebuilding the table"). ``--limit`` builds a small subset.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import gzip
import json
import math
import os
import sys
import time
from importlib import resources
from math import gcd
from pathlib import Path

import numpy as np
import pandas as pd

from shieldmap import elements as _el
from shieldmap import sources as _src
from shieldmap import transmission as _tr

MIN_DENSITY = 1.0
STABLE_E_HULL = 0.05
ARTEFACT_THEO_E_HULL = 0.1
ARTEFACT_ICSD_E_HULL = 0.3
RHO_MAX_MEASURED = 22.65
ARTEFACT_DENSITY = 1.05 * RHO_MAX_MEASURED
PB_DENSITY = 11.34
XTOL_REL = 1e-10
STD_ENERGIES = (10, 15, 20, 30, 40, 50, 60, 80, 100, 150, 200, 300, 400, 500, 600, 661.657, 800, 1000, 1173.228,
                1250, 1332.492, 1500, 2000, 3000, 4000, 5000, 6000, 8000, 10000, 15000)
PB_TARGETS_MM = (0.25, 0.35, 0.50)
MP_FIELDS = ["material_id", "formula_pretty", "chemsys", "composition", "composition_reduced", "elements",
             "nelements", "density", "volume", "nsites", "energy_above_hull", "formation_energy_per_atom",
             "is_stable", "theoretical", "database_IDs", "band_gap", "is_gap_direct", "is_metal", "symmetry",
             "deprecated"]
CHUNK = 4000


# ------------------------------------------------------------------------------------------------- MP
LEGACY_ID_MAX = 3347529         # Materials Project IDs up to this value keep the numeric form mp-<n>


def canonical_id(material_id: str) -> tuple[str, int]:
    """(display ID, integer value) of an MP ID given as 'mp-149' or in the alphabetic form 'mp-aaaaaaft' of recent
    API versions; as on the Materials Project website, IDs up to 3347529 are shown as mp-<n>, later ones keep the
    alphabetic form."""
    prefix, _, body = str(material_id).partition("-")
    if body.isdigit():
        n = int(body)
        alpha = ""
        x = n
        while True:
            alpha = chr(97 + x % 26) + alpha
            x //= 26
            if x == 0:
                break
        alpha = alpha.rjust(8, "a")
    elif body.isalpha() and body.islower():
        n = 0
        for ch in body:
            n = n * 26 + (ord(ch) - 97)
        alpha = body
    else:
        raise ValueError(f"unrecognised material ID {material_id!r}")
    return (f"{prefix}-{n}" if n <= LEGACY_ID_MAX else f"{prefix}-{alpha}"), n


def fetch_mp(api_key: str | None = None) -> tuple[list[dict], str]:
    """All non-deprecated summary documents (official API). Returns (documents, database version)."""
    from mp_api.client import MPRester
    key = api_key or os.environ.get("MP_API_KEY")
    if not key:
        raise RuntimeError("set MP_API_KEY (Materials Project API key) or give --mp-json")
    with MPRester(key, use_document_model=False, mute_progress_bars=True) as mpr:
        db = str(getattr(mpr, "db_version", None) or mpr.get_database_version())
        docs = mpr.materials.summary.search(deprecated=False, fields=MP_FIELDS, chunk_size=1000)
    return [dict(d) for d in docs], db


def read_mp_json(path: Path) -> list[dict]:
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        text = f.read()
    text = text.strip()
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def entries_table(docs: list[dict]) -> tuple[pd.DataFrame, list[dict]]:
    from pymatgen.core import Composition
    rows, comps = [], []
    for d in docs:
        if d.get("deprecated"):
            continue
        mid, num = canonical_id(d["material_id"])
        comp = {str(k): float(v) for k, v in d["composition"].items()}
        sym = d.get("symmetry") or {}
        icsd = list((d.get("database_IDs") or {}).get("icsd") or [])
        els = sorted(comp, key=_el.atomic_number)
        rows.append({
            "material_id": mid, "_prefix": mid.split("-")[0], "_id": num, "formula": d.get("formula_pretty"),
            "formula_reduced": Composition(comp).reduced_formula, "chemical_system": d.get("chemsys"),
            "elements": " ".join(els), "n_elements": len(els), "n_sites": d.get("nsites"),
            "spacegroup_number": sym.get("number"),
            "crystal_system": None if sym.get("crystal_system") is None else str(sym["crystal_system"]),
            "density_mp_g_cm3": d.get("density"), "energy_above_hull_eV_atom": d.get("energy_above_hull"),
            "formation_energy_eV_atom": d.get("formation_energy_per_atom"),
            "theoretical": bool(d.get("theoretical")), "n_icsd_entries": len(icsd),
            "band_gap_eV": d.get("band_gap"), "is_gap_direct": d.get("is_gap_direct"), "is_metal": d.get("is_metal"),
        })
        comps.append(comp)
    t = pd.DataFrame(rows)
    for c in ("density_mp_g_cm3", "energy_above_hull_eV_atom", "formation_energy_eV_atom", "band_gap_eV"):
        t[c] = t[c].astype("float64")
    return t, comps


def eligible(t: pd.DataFrame) -> np.ndarray:
    noble = _el.noble_gases()
    ng = t["elements"].map(lambda s: bool(set(s.split()) & noble)).to_numpy(bool)
    return ((t["density_mp_g_cm3"] >= MIN_DENSITY).to_numpy() & t["energy_above_hull_eV_atom"].notna().to_numpy()
            & ~ng)


def polymorph_flags(t: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    order = t.sort_values(["formula_reduced", "energy_above_hull_eV_atom", "_prefix", "_id"], kind="mergesort")
    r1 = order.groupby("formula_reduced", sort=False).head(1).index
    icsd = order[~order["theoretical"]]
    r2_icsd = icsd.groupby("formula_reduced", sort=False).head(1)
    no_icsd = set(order["formula_reduced"]) - set(r2_icsd["formula_reduced"])
    r2 = r2_icsd.index.union(order[order["formula_reduced"].isin(no_icsd)]
                             .groupby("formula_reduced", sort=False).head(1).index)
    a = np.zeros(len(t), bool); a[t.index.get_indexer(r1)] = True
    b = np.zeros(len(t), bool); b[t.index.get_indexer(r2)] = True
    return a, b


# ------------------------------------------------------------------------------------------------- flags
def _states(symbol: str, cache: dict = {}) -> tuple[int, ...]:  # noqa: B006 - deliberate memo
    if symbol not in cache:
        from pymatgen.core import Element
        e = Element(symbol)
        extra = tuple(e.icsd_oxidation_states) if (e.is_transition_metal or e.is_lanthanoid) else ()
        cache[symbol] = tuple(sorted({int(x) for x in tuple(e.common_oxidation_states) + extra if x > 0}))
    return cache[symbol]


def fully_oxidised(comp: dict[str, float]) -> bool:
    """Anions only O (-2) and F (-1); every other element in a positive common oxidation state of pymatgen (for
    d-block metals and lanthanides also the positive ICSD states), with charge balance (mixed valence allowed)."""
    if not ({"O", "F"} & set(comp)):
        return False
    target = 2 * comp.get("O", 0) + comp.get("F", 0)
    lo = hi = 0.0
    g = 0
    for el, n in comp.items():
        if el in ("O", "F"):
            continue
        st = _states(el)
        if not st:
            return False
        lo += n * st[0]; hi += n * st[-1]
        for a, b in zip(st, st[1:]):
            g = gcd(g, int(b - a))
    if not (lo - 1e-9 <= target <= hi + 1e-9):
        return False
    if g == 0:
        return abs(target - lo) < 1e-9
    k = (target - lo) / g
    return abs(k - round(k)) < 1e-9


def element_abundances(reference: pd.DataFrame) -> dict[str, float]:
    """Per-element crustal abundance (ppm) recovered from the compound values of a crystals table.

    The value of a single-element entry is that element's abundance. An element without an eligible single-element
    entry (H, Li, K, ...) takes the value of a compound whose other elements are all known and more abundant than the
    compound value, since that minimum can only come from the element itself.
    """
    t = reference[["elements", "min_crustal_abundance_ppm"]].dropna()
    one = t[~t["elements"].str.contains(" ")]
    ab = one.groupby("elements")["min_crustal_abundance_ppm"].min().to_dict()
    rest = t[t["elements"].str.contains(" ")]
    pairs = list(zip(rest["elements"].str.split(), rest["min_crustal_abundance_ppm"].to_numpy(float)))
    for _ in range(5):
        found: dict[str, set] = {}
        for els, v in pairs:
            unknown = [e for e in els if e not in ab]
            if len(unknown) != 1:
                continue
            if min(ab[e] for e in els if e in ab) > v:
                found.setdefault(unknown[0], set()).add(v)
        new = {e: next(iter(v)) for e, v in found.items() if len(v) == 1}
        if not new:
            break
        ab.update(new)
    return ab


def _cells() -> pd.DataFrame:
    with resources.files("shieldmap").joinpath("package_data/density_cells.csv").open("r", encoding="utf-8") as f:
        return pd.read_csv(f)


LANTHANIDES = frozenset("La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu".split())
ACTINIDES = frozenset("Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm Md No Lr".split())
MAGNETIC_3D = frozenset("V Cr Mn Fe Co Ni".split())
HALOGENS = frozenset("F Cl Br I".split())
CHALCOGENS = frozenset("S Se Te".split())
NONMETALS = frozenset("H B C N O F Si P S Cl As Se Br Te I He Ne Ar Kr Xe Rn".split())


def compound_class(els: set[str]) -> str:
    """Class of the density calibration (precedence f_electron > lanthanide > 3d_magnetic > halide > oxide >
    chalcogenide > intermetallic > other)."""
    if els & ACTINIDES:
        return "f_electron"
    if els & LANTHANIDES:
        return "lanthanide"
    if els & MAGNETIC_3D:
        return "3d_magnetic"
    if els & HALOGENS:
        return "halide"
    if "O" in els:
        return "oxide"
    if els & CHALCOGENS:
        return "chalcogenide"
    if not (els & NONMETALS):
        return "intermetallic"
    return "other"


def model_density_point(t: pd.DataFrame) -> np.ndarray:
    """Density at the point of the calibration-cell median ratio (unmeasured entries)."""
    cells = _cells()
    look = {(r.status, r.density_lo, r["class"], r.stability): r.median_delta for _, r in cells.iterrows()}
    bins = {s: sorted(set(cells.loc[cells.status == s, "density_lo"])) for s in ("observed", "theoretical")}
    rho = t["density_mp_g_cm3"].to_numpy(float)
    out = np.empty(len(t))
    for i, (theo, r, e, els) in enumerate(zip(t["theoretical"], rho, t["energy_above_hull_eV_atom"],
                                              t["elements"])):
        status = "theoretical" if theo else "observed"
        lo = max(b for b in bins[status] if b <= r)
        stab = "stable" if e <= STABLE_E_HULL else "unstable"
        cls = compound_class(set(els.split())) if status == "observed" else "*"
        cands = ([(status, lo, "*", stab), (status, lo, "*", "*")] if theo else
                 [(status, lo, cls, stab), (status, lo, "*", stab), (status, lo, cls, "*"), (status, lo, "*", "*")])
        delta = next(look[k] for k in cands if k in look)
        delta = max(delta, r / RHO_MAX_MEASURED - 1.0)
        out[i] = r / (1.0 + delta)
    return out


# ------------------------------------------------------------------------------------------------- physics
def _tag(name: str, pb_mm: float) -> str:
    q, th = name.split("_th")
    return f"{q.lower()}_{th}deg_pb{pb_mm:.2f}mm".replace(".", "")


def _ekey(e: float) -> str:
    return f"{e:.6f}".rstrip("0").rstrip(".").replace(".", "_") + "keV"


def physics_columns(comps: list[dict], xcom=None, air=None, verbose: bool = True) -> dict[str, np.ndarray]:
    """mu/rho at the standard energies and mass thickness for every source (float32, as in the published table)."""
    from shieldmap.xcom import XcomTable
    tab = xcom if xcom is not None else XcomTable()
    srcs = [_src.get("Cs-137"), _src.get("Co-60")] + [_src.get(f"{q}_th{a}") for q in _src.XRAY_QUALITIES
                                                     for a in _src.ANODE_ANGLES]
    e_all = np.unique(np.concatenate([np.array(STD_ENERGIES, float)] + [s.energy_keV for s in srcs]))
    zs = sorted({_el.atomic_number(s) for c in comps for s in c} | {82})
    el_mr = np.zeros((_el.Z_MAX, e_all.size))
    for z in zs:
        el_mr[z - 1] = tab.mu_rho(z, e_all, coherent=True)
    n = len(comps)
    W = np.zeros((n, _el.Z_MAX))
    for i, c in enumerate(comps):
        W[i] = _el.mass_fractions(c)
    out: dict[str, np.ndarray] = {}
    std_idx = np.searchsorted(e_all, np.array(STD_ENERGIES, float))
    weights, targets, idx = {}, {}, {}
    for s in srcs:
        ix = np.searchsorted(e_all, s.energy_keV)
        idx[s.name] = ix
        w = s.weights("air_kerma", air=air)
        weights[s.name] = w
        mu_pb = el_mr[81, ix] * PB_DENSITY
        if s.kind == "radionuclide":
            targets[s.name] = [("", 0.01)]
        else:
            targets[s.name] = [(_tag(s.name, pb), float(np.exp(_tr.log_transmission(mu_pb[None, :], w,
                                                                                       np.array([pb / 10.0]))[0])))
                               for pb in PB_TARGETS_MM]
    cols_std = {f"mu_rho_{_ekey(e)}_cm2_g": np.empty(n, np.float32) for e in STD_ENERGIES}
    cols_q = {}
    for s in srcs:
        for tag, _ in targets[s.name]:
            name = "cs137" if s.name == "Cs-137" else "co60" if s.name == "Co-60" else tag
            cols_q[(s.name, tag)] = (f"mass_thickness_{name}_g_cm2", np.empty(n, np.float32))
    t0 = time.time()
    for a in range(0, n, CHUNK):
        b = min(n, a + CHUNK)
        mr = W[a:b] @ el_mr
        for j, e in enumerate(STD_ENERGIES):
            cols_std[f"mu_rho_{_ekey(e)}_cm2_g"][a:b] = mr[:, std_idx[j]]
        for s in srcs:
            m = mr[:, idx[s.name]]
            for tag, T in targets[s.name]:
                q = _tr.solve_thickness(m, weights[s.name], T, XTOL_REL)
                cols_q[(s.name, tag)][1][a:b] = q
        if verbose:
            el = time.time() - t0
            print(f"  requirements: {b}/{n} entries, {el:.0f} s", file=sys.stderr, flush=True)
    out.update(cols_std)
    for name, arr in cols_q.values():
        out[name] = arr
    return out


# ------------------------------------------------------------------------------------------------- table
COLUMN_ORDER_HEAD = [
    "material_id", "formula", "formula_reduced", "chemical_system", "elements", "n_elements", "n_sites",
    "spacegroup_number", "crystal_system", "mp_database_version", "mp_retrieved", "density_mp_g_cm3",
    "density_point_g_cm3", "density_point_source", "energy_above_hull_eV_atom", "formation_energy_eV_atom", "stable",
    "contains_pb", "lead_free", "contains_radioactive", "non_radioactive", "theoretical", "observed",
    "n_icsd_entries", "band_gap_eV", "band_gap_functional", "is_gap_direct", "is_metal", "min_crustal_abundance_ppm",
    "contains_hydrogen", "fully_oxidised", "artefact", "artefact_theoretical_far_from_hull",
    "artefact_denser_than_cap", "artefact_icsd_far_from_hull", "selected_polymorph", "lowest_energy_polymorph"]


def build_table(docs: list[dict], db_version: str, retrieved: str, reference: pd.DataFrame | None = None,
                xcom=None, air=None, verbose: bool = True) -> pd.DataFrame:
    t, comps = entries_table(docs)
    keep = eligible(t)
    t = t[keep].reset_index(drop=True)
    comps = [c for c, k in zip(comps, keep) if k]
    t = t.sort_values(["_prefix", "_id"], kind="mergesort")
    comps = [comps[i] for i in t.index]
    t = t.reset_index(drop=True)
    r1, r2 = polymorph_flags(t)
    els = t["elements"].map(lambda s: set(s.split()))
    radio = _el.radioactive_elements()
    eh = t["energy_above_hull_eV_atom"].to_numpy(float)
    theo = t["theoretical"].to_numpy(bool)
    rho = t["density_mp_g_cm3"].to_numpy(float)
    t["mp_database_version"] = db_version
    t["mp_retrieved"] = retrieved
    t["stable"] = eh <= STABLE_E_HULL
    t["contains_pb"] = els.map(lambda s: "Pb" in s).to_numpy(bool)
    t["lead_free"] = ~t["contains_pb"]
    t["contains_radioactive"] = els.map(lambda s: bool(s & radio)).to_numpy(bool)
    t["non_radioactive"] = ~t["contains_radioactive"]
    t["observed"] = ~theo
    t["band_gap_functional"] = "GGA/GGA+U (Materials Project summary)"
    t["contains_hydrogen"] = els.map(lambda s: "H" in s).to_numpy(bool)
    from pymatgen.core import Composition
    # evaluated on the reduced formula (per formula unit, as in the published table)
    t["fully_oxidised"] = [fully_oxidised(Composition(f).get_el_amt_dict()) if ("O" in e or "F" in e) else False
                           for f, e in zip(t["formula_reduced"], els)]
    t["artefact_theoretical_far_from_hull"] = theo & (eh > ARTEFACT_THEO_E_HULL)
    t["artefact_denser_than_cap"] = rho > ARTEFACT_DENSITY
    t["artefact_icsd_far_from_hull"] = ~theo & (eh > ARTEFACT_ICSD_E_HULL)
    t["artefact"] = (t["artefact_theoretical_far_from_hull"] | t["artefact_denser_than_cap"]
                     | t["artefact_icsd_far_from_hull"])
    t["selected_polymorph"] = r2
    t["lowest_energy_polymorph"] = r1
    # abundance and density point
    ab = element_abundances(reference) if reference is not None else {}
    t["min_crustal_abundance_ppm"] = [min((ab.get(e, np.nan) for e in s), default=np.nan)
                                      if all(e in ab for e in s) else np.nan for s in els]
    point = model_density_point(t)
    source = np.full(len(t), "model (calibration-cell median)", dtype=object)
    if reference is not None:
        ref = reference.set_index("material_id")
        meas = ref[ref["density_point_source"].str.startswith("measured")]
        hit = t["material_id"].isin(meas.index).to_numpy()
        ids = t.loc[hit, "material_id"]
        point[hit] = meas.loc[ids, "density_point_g_cm3"].to_numpy(float)
        source[hit] = meas.loc[ids, "density_point_source"].to_numpy()
    t["density_point_g_cm3"] = point
    t["density_point_source"] = source
    phys = physics_columns(comps, xcom=xcom, air=air, verbose=verbose)
    for tag in ["cs137", "co60"] + [_tag(f"{q}_th12", pb) for q in _src.XRAY_QUALITIES for pb in PB_TARGETS_MM]:
        phys[f"thickness_{tag}_cm"] = phys[f"mass_thickness_{tag}_g_cm2"].astype(np.float64) / point
    t = pd.concat([t, pd.DataFrame(phys, index=t.index)], axis=1)
    mu_cols = [f"mu_rho_{_ekey(e)}_cm2_g" for e in STD_ENERGIES]
    mass_cols = [f"mass_thickness_{_tag(f'{q}_th{a}', pb)}_g_cm2" for q in _src.XRAY_QUALITIES
                 for a in _src.ANODE_ANGLES for pb in PB_TARGETS_MM] + ["mass_thickness_cs137_g_cm2",
                                                                         "mass_thickness_co60_g_cm2"]
    thick_cols = [f"thickness_{_tag(f'{q}_th12', pb)}_cm" for q in _src.XRAY_QUALITIES for pb in PB_TARGETS_MM] + \
                 ["thickness_cs137_cm", "thickness_co60_cm"]
    t["n_sites"] = t["n_sites"].astype("int64")
    t["spacegroup_number"] = t["spacegroup_number"].astype("int64")
    return t[COLUMN_ORDER_HEAD + mu_cols + mass_cols + thick_cols]


def compare(new: pd.DataFrame, ref: pd.DataFrame) -> dict:
    """Largest relative differences between a rebuilt table and the reference, over the common entries."""
    m = new.merge(ref, on="material_id", suffixes=("", "_ref"))
    out = {"n_new": int(len(new)), "n_reference": int(len(ref)), "n_common": int(len(m)), "max_rel_diff": {},
           "mismatched_flags": {}}
    for c in new.columns:
        if c == "material_id" or c + "_ref" not in m.columns:
            continue
        a, b = m[c], m[c + "_ref"]
        if pd.api.types.is_float_dtype(a) and pd.api.types.is_float_dtype(b):
            a = a.to_numpy(float); b = b.to_numpy(float)
            both = np.isfinite(a) & np.isfinite(b)
            nan_mismatch = int((np.isfinite(a) != np.isfinite(b)).sum())
            den = np.where(b[both] == 0, 1.0, np.abs(b[both]))
            rel = float(np.max(np.abs(a[both] - b[both]) / den)) if both.any() else 0.0
            out["max_rel_diff"][c] = {"max_rel": rel, "nan_mismatch": nan_mismatch}
        else:
            missing = a.isna().to_numpy() & b.isna().to_numpy()          # None and NaN both mean "no value"
            bad = int(((a.astype(str) != b.astype(str)).to_numpy() & ~missing).sum())
            if bad:
                out["mismatched_flags"][c] = bad
    return out


# ------------------------------------------------------------------------------------------------- CLI
def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--out", required=True, help="output folder (shieldmap_crystals.parquet and .csv)")
    p.add_argument("--mp-json", default=None, help="saved MP summary documents (JSON or JSON lines, .gz allowed) "
                                                   "instead of querying the API with MP_API_KEY")
    p.add_argument("--mp-version", default=None, help="database version of --mp-json (recorded in the table)")
    p.add_argument("--retrieved", default=None, help="retrieval date of --mp-json (YYYY-MM-DD)")
    p.add_argument("--reference-dir", default=None,
                   help="folder of the published crystals table, for the measured densities and the element "
                        "abundances (default: --data-dir rules: SHIELDMAP_DATA_DIR, else download)")
    p.add_argument("--limit", type=int, default=None, help="keep only N documents (a quick test)")
    p.add_argument("--no-csv", action="store_true", help="write the Parquet file only")
    p.add_argument("--compare", action="store_true", help="report differences to the reference table")


def main_cli(a) -> int:
    from shieldmap.data import load_crystals
    t0 = time.time()
    if a.mp_json:
        docs = read_mp_json(Path(a.mp_json))
        db = a.mp_version or "unknown"
        retrieved = a.retrieved or "unknown"
    else:
        docs, db = fetch_mp()
        retrieved = _dt.date.today().isoformat()
    if a.limit:
        docs = docs[: a.limit]
    print(f"shieldmap build: {len(docs)} MP documents, database version {db}", file=sys.stderr)
    ref = load_crystals(a.reference_dir)
    t = build_table(docs, db, retrieved, reference=ref)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t.to_parquet(out / "shieldmap_crystals.parquet", index=False, compression="zstd")
    if not a.no_csv:
        t.to_csv(out / "shieldmap_crystals.csv", index=False, lineterminator="\n")
    print(f"shieldmap build: {len(t)} crystals written to {out} in {time.time() - t0:.0f} s", file=sys.stderr)
    if a.compare:
        print(json.dumps(compare(t, ref), indent=1))
    return 0
