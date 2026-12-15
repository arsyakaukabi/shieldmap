"""Unit tests of the public API that need neither network nor the full table."""
import math

import numpy as np
import pandas as pd
import pytest

import shieldmap as sm
import importlib
from shieldmap import elements, nist, sources, transmission
from shieldmap.crystals import Requirements, parse_requirement, requirements_from


# ------------------------------------------------------------------------------------------------- elements
def test_parse_formula():
    assert elements.parse_formula("Bi2O3") == {"Bi": 2, "O": 3}
    assert elements.parse_formula("Ca(OH)2") == {"Ca": 1, "O": 2, "H": 2}
    assert elements.parse_formula("CuSO4·5H2O") == {"Cu": 1, "S": 1, "O": 9, "H": 10}
    assert elements.parse_formula("Fe0.95O") == {"Fe": 0.95, "O": 1}
    with pytest.raises(ValueError):
        elements.parse_formula("Xx2")
    with pytest.raises(ValueError):
        elements.parse_formula("Ca(OH")


def test_mass_fractions():
    w = elements.mass_fractions("H2O")
    m = elements.atomic_masses()
    assert w.sum() == pytest.approx(1.0)
    assert w[0] == pytest.approx(2 * m[0] / (2 * m[0] + m[7]))
    assert set(elements.radioactive_elements()) >= {"Tc", "Pm", "Po", "U", "Np"}
    assert "Bi" not in elements.radioactive_elements()


# ------------------------------------------------------------------------------------------------- transmission
def test_solve_thickness_monoenergetic():
    mu = np.array([[0.5], [2.0]])
    x = transmission.solve_thickness(mu, np.array([1.0]), 0.01)
    assert x == pytest.approx(math.log(100) / mu[:, 0], rel=1e-9)


def test_solve_thickness_polyenergetic():
    mu = np.array([[0.2, 1.0, 5.0]])
    w = np.array([0.5, 0.3, 0.2])
    x = transmission.solve_thickness(mu, w, 0.05)[0]
    t = np.exp(transmission.log_transmission(mu, w, np.array([x]))[0])
    assert t == pytest.approx(0.05, rel=1e-9)
    assert math.log(20) / 5.0 < x < math.log(20) / 0.2


# ------------------------------------------------------------------------------------------------- sources
def test_sources():
    assert sources.canonical("cs137") == "Cs-137"
    assert sources.canonical("RQR6") == "RQR6_th12"
    assert sources.canonical("rqr8_th16") == "RQR8_th16"
    assert len(sources.available()) == 14
    co = sources.get("Co-60")
    assert list(co.energy_keV) == [1173.228, 1332.492]
    x = sources.get("RQR6")
    assert x.kind == "xray" and x.energy_keV.size > 100 and x.energy_keV.max() < 80.0
    assert sources.get("1 MeV").energy_keV[0] == 1000.0
    assert sources.source_info("RQR6")["tube_voltage_kV"] == 80.0
    with pytest.raises(ValueError):
        sources.get("RQR7")


# ------------------------------------------------------------------------------------------------- NIST page parser
AIR_HTML = b"""<html><head><title>Air</title><script>var token='abc';</script></head><body>
<table><tr><td>1.00000E-03</td><td>3.606E+03</td><td>3.599E+03</td></tr>
<tr><td>3.20290E-03</td><td>1.625E+02</td><td>1.576E+02</td></tr>
<tr><td>18 K</td><td>3.20290E-03</td><td>1.788E+02</td><td>1.723E+02</td></tr>
<tr><td>1.00000E-02</td><td>5.120E+00</td><td>4.742E+00</td></tr></table>
<pre>
   1.00000E-03  3.606E+03  3.599E+03
   3.20290E-03  1.625E+02  1.576E+02
18 K   3.20290E-03  1.788E+02  1.723E+02
   1.00000E-02  5.120E+00  4.742E+00
</pre></body></html>"""


def test_air_page_parser():
    rows = nist.parse_air_page(AIR_HTML)
    assert [r["energy_keV"] for r in rows] == [1.0, 3.2029, 3.2029, 10.0]
    assert rows[2]["edge"] == "18 K"
    other = AIR_HTML.replace(b"var token='abc';", b"var token='xyz';")
    assert nist.html_content_sha256(AIR_HTML) == nist.html_content_sha256(other)


def test_air_page_parser_rejects_mismatch():
    bad = AIR_HTML.replace(b"<td>5.120E+00</td>", b"<td>5.121E+00</td>")
    with pytest.raises(nist.NistDataError):
        nist.parse_air_page(bad)


# ------------------------------------------------------------------------------------------------- attenuation
def test_attenuation_monoenergetic(fake_xcom):
    r = sm.attenuation("Bi2O3", 8.9, energy_keV=661.657, xcom=fake_xcom)
    mr = fake_xcom.compound_mu_rho(elements.mass_fractions("Bi2O3"), [661.657])[0]
    assert r.mu_rho_cm2_g == pytest.approx(mr)
    assert r.mu_cm == pytest.approx(mr * 8.9)
    assert r.mass_thickness_g_cm2 == pytest.approx(math.log(100) / mr)
    assert r.thickness_cm == pytest.approx(r.mass_thickness_g_cm2 / 8.9)
    r2 = sm.attenuation("Bi2O3", energy_keV=661.657, transmission=0.1, xcom=fake_xcom)
    assert r2.thickness_cm is None and r2.mass_thickness_g_cm2 == pytest.approx(math.log(10) / mr)
    assert "mass thickness" in str(r)


def test_attenuation_xray_match_lead(fake_xcom, fake_air):
    pb = sm.attenuation("Pb", 11.34, source="RQR6", match_lead_mm=0.35, xcom=fake_xcom, air=fake_air)
    assert pb.thickness_cm == pytest.approx(0.035, rel=1e-8)
    assert pb.mu_rho_cm2_g is None
    w = sm.attenuation("W", 19.3, source="RQR6", transmission=pb.transmission, xcom=fake_xcom, air=fake_air)
    assert w.mass_thickness_g_cm2 > 0


# ------------------------------------------------------------------------------------------------- requirements
def test_parse_requirement():
    assert parse_requirement("band_gap>=3.1") == {"min_band_gap_eV": 3.1}
    assert parse_requirement("exclude=w,bi") == {"exclude_elements": ("W", "Bi")}
    assert parse_requirement("e_hull<=0.1") == {"stable": True, "max_e_hull": 0.1}
    r = requirements_from(["practical", "abundance>=1"])
    assert r.lead_free and r.non_radioactive and r.stable and r.observed and r.min_abundance_ppm == 1.0
    assert str(sm.PRACTICAL) == "non_radioactive & lead_free & stable & observed"
    with pytest.raises(ValueError):
        parse_requirement("cheap")


def test_requirements_mask():
    df = pd.DataFrame({
        "contains_radioactive": [False, True, False, False], "contains_pb": [False, False, True, False],
        "energy_above_hull_eV_atom": [0.0, 0.0, 0.0, 0.2], "theoretical": [False, False, False, True],
        "band_gap_eV": [4.0, 0.0, np.nan, 3.0], "min_crustal_abundance_ppm": [2.0, 1.0, 0.5, np.nan],
        "elements": ["Bi O F", "U", "Pb", "W O"], "fully_oxidised": [True, False, False, True],
        "n_icsd_entries": [3, 1, 0, 0], "contains_hydrogen": [False, False, False, False]})
    assert list(sm.PRACTICAL.mask(df)) == [True, False, False, False]
    assert list(Requirements(min_band_gap_eV=3.1).mask(df)) == [True, False, False, False]
    assert list(Requirements(min_abundance_ppm=1).mask(df)) == [True, True, False, False]
    assert list(Requirements(exclude_elements=("O",)).mask(df)) == [False, True, True, False]
    assert list(Requirements(stable=True, max_e_hull=0.3).mask(df)) == [True, True, True, True]


def test_price_definitions(ci_table):
    # drop-one for a requirement inside the set, addition for one outside it; both are q*(with)/q*(without) - 1
    p = sm.price("lead_free", sm.PRACTICAL, "Cs-137", "thickness", df=ci_table)
    assert "lead_free" not in p.given and p.requirement == "lead_free"
    q = sm.price("band_gap>=3.1", sm.PRACTICAL, "Cs-137", "thickness", df=ci_table)
    assert q.price == pytest.approx(q.with_requirement.value / q.without_requirement.value - 1)
    assert q.increment == pytest.approx(q.with_requirement.value - q.without_requirement.value)
    assert "135 %" in str(q)


def test_rank_and_select(ci_table):
    t = sm.rank("Cs-137", "thickness", sm.PRACTICAL, n=3, df=ci_table)
    assert list(t["formula"])[:1] == ["Ir"] and len(t) == 3
    assert t["relative_to_pb"].iloc[0] == pytest.approx(0.5393, abs=5e-5)
    assert (np.diff(t.iloc[:, 3]) >= 0).all()
    s = sm.select(sm.PRACTICAL, df=ci_table)
    assert s["lead_free"].all() and s["observed"].all() and not s["artefact"].any()
    allp = sm.select(sm.NONE, polymorphs="all", artefact_screened=False, df=ci_table)
    assert len(allp) == len(ci_table)


def test_any_energy_from_table(ci_table):
    q, col = sm.crystals.requirement_values(ci_table, energy_keV=100, basis="mass_thickness", transmission=0.1)
    assert q == pytest.approx(math.log(10) / ci_table["mu_rho_100keV_cm2_g"].to_numpy(float))
    assert col.min_energy_keV == 100


def test_hydrogen_rule(ci_table):
    with_h = sm.frontier("Co-60", "mass_thickness", exclude_hydrogen=False, df=ci_table)
    auto = sm.frontier("Co-60", "mass_thickness", df=ci_table)
    assert with_h.formula == "H5NO" and auto.formula == "Bi"
    assert sm.frontier("Cs-137", "mass_thickness", df=ci_table).formula == "Bi"


def test_errors(ci_table):
    with pytest.raises(ValueError):
        sm.frontier("Co-60", "thickness", transmission=0.1, df=ci_table)
    with pytest.raises(ValueError):
        sm.frontier("RQR6", "thickness", pb_target_mm=0.3, df=ci_table)
    with pytest.raises(ValueError):
        sm.frontier("Cs-137", "volume", df=ci_table)
    assert importlib.import_module("shieldmap.attenuation").PB_DENSITY == 11.34
