"""Full-table check: the product's prices and frontiers equal those of the published prices and frontier tables.

Needs SHIELDMAP_DATA_DIR pointing at the data record (shieldmap_crystals, shieldmap_prices, shieldmap_frontier).
"""
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import shieldmap as sm

pytestmark = pytest.mark.fulldata

CORE = {"non_radioactive", "lead_free", "stable", "observed", "band_gap>=3.1eV", "abundance>=1ppm"}
DENSITY = {"measured-density point": "point", "Materials Project": "mp", "not applicable": "point"}
VARIANT = {"standard": (), "hydrogen-containing crystals excluded": ("no_hydrogen",)}
STD_E = {10, 15, 20, 30, 40, 50, 60, 80, 100, 150, 200, 300, 400, 500, 600, 661.657, 800, 1000, 1173.228, 1250,
         1332.492, 1500, 2000, 3000, 4000, 5000, 6000, 8000, 10000, 15000}


def _req(text: str) -> str | None:
    if "&" in text or "(" in text:
        return None
    t = text.replace("eV", "").replace("ppm", "")
    m = re.fullmatch(r"exclude_(\w+)", t)
    return f"exclude={m.group(1)}" if m else t


def _given(variant: str) -> tuple | None:
    if variant in VARIANT:
        return VARIANT[variant]
    m = re.fullmatch(r"practical set without (\w+)-containing crystals", variant)
    return (f"exclude={m.group(1)}",) if m else None


@pytest.fixture(scope="module")
def tables():
    d = Path(os.environ["SHIELDMAP_DATA_DIR"])
    return (pd.read_parquet(d / "shieldmap_crystals.parquet"), pd.read_parquet(d / "shieldmap_prices.parquet"),
            pd.read_parquet(d / "shieldmap_frontier.parquet"))


def _cases(p: pd.DataFrame) -> pd.DataFrame:
    p = p[(p.reference_set == "practical set") & (p.source_detail == "")]
    p = p[p.variant.map(lambda v: _given(v) is not None)]
    p = p[p.requirement.map(lambda r: _req(r) is not None)]
    radio = p.source.isin(["Cs-137", "Co-60"])
    ref_beam = (p.source == "RQR6") & (p.anode_angle_deg == 12) & np.isclose(p.pb_target_mm, 0.35)
    xray = p.source.str.startswith("RQR") & p.requirement.isin(CORE) & (p.variant == "standard")
    mono = (p.source == "single line") & p.energy_keV.round(3).isin(STD_E) & p.requirement.isin(CORE) \
        & (p.variant == "standard")
    return p[radio | ref_beam | xray | mono]


def test_prices_equal_published_table(tables):
    crystals, prices, _ = tables
    cases = _cases(prices)
    assert len(cases) > 1500
    bad = []
    for r in cases.itertuples():
        given = sm.requirements_from(["practical", *_given(r.variant)])
        src = f"{r.source}_th{int(r.anode_angle_deg)}" if r.source.startswith("RQR") else (
            None if r.source == "single line" else r.source)
        hyd = "no_hydrogen" in _given(r.variant)
        p = sm.price(_req(r.requirement), given, src, r.basis, energy_keV=r.energy_keV if src is None else None,
                     pb_target_mm=r.pb_target_mm if r.source.startswith("RQR") else None,
                     density=DENSITY[r.density], exclude_hydrogen=hyd, df=crystals)
        ok = (abs(p.price - r.price) <= 1e-6 * max(1.0, abs(r.price))
              and p.with_requirement.formula == r.frontier_with_formula
              and p.without_requirement.formula == r.frontier_without_formula)
        if not ok:
            bad.append((r.source, r.energy_keV, r.anode_angle_deg, r.pb_target_mm, r.basis, r.density, r.variant,
                        r.requirement, r.price, p.price, r.frontier_with_formula, p.with_requirement.formula))
    assert not bad, f"{len(bad)} of {len(cases)} differ, e.g. {bad[:5]}"


def test_frontiers_equal_published_table(tables):
    crystals, _, frontier = tables
    f = frontier[(frontier.polymorph_rule == "selected") & (frontier.set_name == "practical")
                 & (frontier.radioactive_definition == "no stable isotope") & (frontier.base_exclusion == "")
                 & frontier.source.isin(["Cs-137", "Co-60", "RQR5", "RQR6", "RQR8", "RQR9"])]
    assert len(f) > 100
    for r in f.itertuples():
        src = f"{r.source}_th{int(r.anode_angle_deg)}" if r.source.startswith("RQR") else r.source
        got = sm.frontier(src, r.basis, sm.PRACTICAL, pb_target_mm=r.pb_target_mm if r.source.startswith("RQR")
                          else None, density=DENSITY[r.density], exclude_hydrogen=bool(r.hydrogen_excluded),
                          df=crystals)
        assert got.material_id == r.frontier_material_id, r
        assert got.value == pytest.approx(r.value, rel=1e-6), r
