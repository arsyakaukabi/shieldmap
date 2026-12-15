"""The product returns the published numbers.

Runs on the small CI table (tests/fixtures/ci_data: every crystal that sets a frontier below, so the frontiers are
those of the full map) and, with SHIELDMAP_DATA_DIR set, on the full crystals table.
"""
import math

import pytest

import shieldmap as sm
from shieldmap.crystals import pb_reference, requirement_values
from published_values import DENSITY_POINT, FRONTIERS, PB_RELATIVE, PRICES, THICKNESS_CS137_CM


def _printed(value: float, printed: str) -> bool:
    d = len(printed.split(".")[1]) if "." in printed else 0
    return f"{value:.{d}f}" == f"{float(printed):.{d}f}"


@pytest.mark.parametrize("case", PRICES, ids=[f"{c[0]}-{c[1]}-{c[2]}-H{c[3]}" for c in PRICES])
def test_price(table, case):
    source, basis, req, hyd, value, printed, without, with_, incr = case
    p = sm.price(req, sm.PRACTICAL, source, basis, exclude_hydrogen=hyd, df=table)
    assert p.price == pytest.approx(value, abs=5e-7)          # the published value has 6 decimals
    assert p.without_requirement.formula == without
    assert p.with_requirement.formula == with_
    if printed is not None:
        assert _printed(100 * p.price, printed)
    if incr is not None:
        inc = p.increment * (10.0 if basis == "thickness" else 1.0)   # mm or g/cm2
        assert _printed(inc, incr)


@pytest.mark.parametrize("case", FRONTIERS)
def test_frontier(table, case):
    source, basis, hyd, mid, formula = case
    f = sm.frontier(source, basis, sm.PRACTICAL, exclude_hydrogen=hyd, df=table)
    assert (f.material_id, f.formula) == (mid, formula)


@pytest.mark.parametrize("case", PB_RELATIVE)
def test_pb_relative(table, case):
    mid, source, value, printed = case
    row = table[table["material_id"] == mid]
    q, col = requirement_values(row, source, "thickness")
    rel = float(q[0]) / pb_reference(col)
    assert rel == pytest.approx(value, abs=5e-7)
    assert _printed(rel, printed)


@pytest.mark.parametrize("case", DENSITY_POINT)
def test_density_point(table, case):
    mid, value = case
    row = table[table["material_id"] == mid]
    assert float(row["density_point_g_cm3"].iloc[0]) == pytest.approx(value, abs=5e-7)


@pytest.mark.parametrize("case", THICKNESS_CS137_CM)
def test_thickness_text(table, case):
    mid, printed = case
    row = table[table["material_id"] == mid]
    q, _ = requirement_values(row, "Cs-137", "thickness")
    assert _printed(float(q[0]), printed)


def test_transparency_price_headline(table):
    """135 % (thickness) and 5.0 % (mass thickness) at Cs-137, 130 % (thickness) at Co-60."""
    cs_t = sm.price("band_gap>=3.1", source="Cs-137", basis="thickness", df=table).price
    cs_m = sm.price("band_gap>=3.1", source="Cs-137", basis="mass_thickness", df=table).price
    co_t = sm.price("band_gap>=3.1", source="Co-60", basis="thickness", df=table).price
    assert (round(100 * cs_t), f"{100 * cs_m:.1f}", round(100 * co_t)) == (135, "5.0", 130)


def test_set_sizes(table):
    if len(table) < 100000:
        pytest.skip("set sizes need the full table")
    sel = sm.select(sm.PRACTICAL, artefact_screened=False, df=table)
    assert len(sel) == 29846
    assert len(sm.select(sm.requirements_from(["practical", "band_gap>=3.1"]), artefact_screened=False,
                         df=table)) == 5670
    assert len(sm.select(sm.requirements_from(["practical", "abundance>=1"]), artefact_screened=False,
                         df=table)) == 16267
    assert len(table) == 151655
    assert int(table["selected_polymorph"].sum()) == 102806
    assert math.isclose(sm.PRACTICAL.max_e_hull, 0.05)
