"""``shieldmap build`` on a small sample of Materials Project documents (tests/fixtures/mp_summary_sample.jsonl.gz).

Offline: synthetic cross sections replace NIST XCOM, so the physics columns are checked for shape and order, and
every other column against the published table. With network access (SHIELDMAP_NETWORK_TESTS=1) the real NIST data
are downloaded and every column is checked against the published table.
"""
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from shieldmap import build, cli

pytest.importorskip("pymatgen")
pytestmark = pytest.mark.build

SAMPLE = Path(__file__).parent / "fixtures" / "mp_summary_sample.jsonl.gz"
CI_DIR = Path(__file__).parent / "fixtures" / "ci_data"
NON_PHYSICS = ["material_id", "formula", "formula_reduced", "chemical_system", "elements", "n_elements", "n_sites",
               "spacegroup_number", "crystal_system", "density_mp_g_cm3", "density_point_g_cm3",
               "density_point_source", "energy_above_hull_eV_atom", "stable", "contains_pb", "contains_radioactive",
               "theoretical", "observed", "n_icsd_entries", "band_gap_eV", "min_crustal_abundance_ppm",
               "contains_hydrogen", "fully_oxidised", "artefact", "selected_polymorph", "lowest_energy_polymorph"]


def _docs():
    with gzip.open(SAMPLE, "rt", encoding="utf-8") as f:
        return [json.loads(x) for x in f]


def test_canonical_id():
    assert build.canonical_id("mp-aaaaaaft") == ("mp-149", 149)
    assert build.canonical_id("mp-149") == ("mp-149", 149)
    assert build.canonical_id("mp-aaaieinv") == ("mp-aaaieinv", 3731879)
    assert build.canonical_id("mp-3731879") == ("mp-aaaieinv", 3731879)


def test_fully_oxidised():
    assert build.fully_oxidised({"Bi": 1, "O": 1, "F": 1})
    assert build.fully_oxidised({"Hf": 1, "O": 2})
    assert not build.fully_oxidised({"Na": 1, "S": 1, "O": 2})       # S would need +3
    assert not build.fully_oxidised({"W": 1})


def test_build_table_offline(fake_xcom, fake_air, ci_table):
    t = build.build_table(_docs(), "2026.04.13", "2026-10-11", reference=ci_table, xcom=fake_xcom, air=fake_air,
                          verbose=False)
    assert list(t.columns) == list(ci_table.columns)
    ref = ci_table.set_index("material_id")
    assert set(t["material_id"]) <= set(ref.index)
    assert "mp-49" in set(t["material_id"])
    assert not t["elements"].str.contains("Xe").any()                 # noble-gas entries are not eligible
    m = t.set_index("material_id")
    r = ref.loc[m.index]
    for c in NON_PHYSICS[1:]:
        a, b = m[c], r[c]
        if pd.api.types.is_float_dtype(a):
            assert np.allclose(a.to_numpy(float), b.to_numpy(float), rtol=1e-12, equal_nan=True), c
        else:
            assert (a.astype(str) == b.astype(str)).all(), c
    q = m["mass_thickness_cs137_g_cm2"].to_numpy(float)
    assert np.all(np.isfinite(q) & (q > 0))
    assert np.allclose(m["thickness_cs137_cm"], q / m["density_point_g_cm3"])


def test_cli_build_offline(tmp_path, monkeypatch, fake_xcom, fake_air):
    import shieldmap.nist
    import shieldmap.xcom
    monkeypatch.setattr(shieldmap.xcom, "XcomTable", lambda *a, **k: fake_xcom)
    monkeypatch.setattr(shieldmap.nist, "air_table", lambda *a, **k: fake_air)
    rc = cli.main(["build", "--mp-json", str(SAMPLE), "--mp-version", "2026.04.13", "--retrieved", "2026-10-11",
                   "--reference-dir", str(CI_DIR), "--out", str(tmp_path)])
    assert rc == 0
    t = pd.read_parquet(tmp_path / "shieldmap_crystals.parquet")
    c = pd.read_csv(tmp_path / "shieldmap_crystals.csv")
    assert len(t) == len(c) == 98
    assert set(t["mp_database_version"]) == {"2026.04.13"}


@pytest.mark.network
def test_build_matches_published(tmp_path, ci_table):
    t = build.build_table(_docs(), "2026.04.13", "2026-10-11", reference=ci_table, verbose=False)
    cmp = build.compare(t, ci_table)
    assert cmp["n_common"] == len(t)
    assert not cmp["mismatched_flags"]
    for col, d in cmp["max_rel_diff"].items():
        assert d["nan_mismatch"] == 0, col
        assert d["max_rel"] <= 2e-7, (col, d)       # float32 storage of the published table
