"""Tests that download NIST data (set SHIELDMAP_NETWORK_TESTS=1). The XCOM port, the SRD 126 air table and the
packaged spectra reproduce the published table values."""
import math
from pathlib import Path

import numpy as np
import pytest

import shieldmap as sm
from shieldmap import nist

pytestmark = pytest.mark.network
CI_DIR = Path(__file__).parent / "fixtures" / "ci_data"


def test_nist_downloads():
    d = nist.xcom_dir()
    assert (d / "MDATX3.082").exists()
    e, muen = nist.air_table()
    assert e[0] == pytest.approx(nist.AR_K_EDGE_KEV) and e[-1] == 20000.0 and np.all(np.diff(e) > 0)


@pytest.mark.parametrize("mid", ["mp-101", "mp-23074", "mp-91", "mp-352", "mp-1181559", "mp-23152"])
def test_attenuation_reproduces_table(ci_table, mid):
    row = ci_table[ci_table["material_id"] == mid].iloc[0]
    kw = {"data_dir": CI_DIR}
    cs = sm.attenuation(mid, source="Cs-137", **kw)
    co = sm.attenuation(mid, source="Co-60", **kw)
    x = sm.attenuation(mid, source="RQR6", match_lead_mm=0.35, **kw)
    e = sm.attenuation(mid, energy_keV=100, **kw)
    assert np.float32(cs.mass_thickness_g_cm2) == row["mass_thickness_cs137_g_cm2"]
    assert np.float32(co.mass_thickness_g_cm2) == row["mass_thickness_co60_g_cm2"]
    assert np.float32(x.mass_thickness_g_cm2) == row["mass_thickness_rqr6_12deg_pb035mm_g_cm2"]
    assert np.float32(e.mu_rho_cm2_g) == row["mu_rho_100keV_cm2_g"]
    assert cs.thickness_cm == pytest.approx(row["thickness_cs137_cm"], rel=2e-7)
    assert x.transmission == pytest.approx(0.028773, abs=5e-7)


def test_lead_reference():
    pb = sm.attenuation("Pb", 11.34, source="Cs-137")
    assert pb.thickness_cm == pytest.approx(3.685115074324983, rel=1e-9)
    pb60 = sm.attenuation("Pb", 11.34, source="Co-60")
    assert pb60.thickness_cm == pytest.approx(6.941676802566447, rel=1e-9)


def test_any_energy_by_xcom(ci_table):
    q, _ = sm.crystals.requirement_values(ci_table, energy_keV=88.0, basis="mass_thickness")
    e = sm.attenuation("Bi", energy_keV=88.0)
    i = int(np.flatnonzero(ci_table["material_id"].to_numpy() == "mp-23152")[0])
    assert q[i] == pytest.approx(e.mass_thickness_g_cm2, rel=1e-12)
    assert e.mass_thickness_g_cm2 == pytest.approx(math.log(100) / e.mu_rho_cm2_g)
