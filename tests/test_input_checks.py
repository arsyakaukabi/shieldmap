"""Input checks and requirement spellings (offline; CI table and synthetic cross sections)."""
import importlib
import math
import warnings
from pathlib import Path

import pytest

import shieldmap as sm
from shieldmap import cli, sources
from shieldmap.crystals import PRACTICAL, Requirements, as_requirements, parse_requirement, requirements_from

CI_DIR = Path(__file__).parent / "fixtures" / "ci_data"


def _run(capsys, args):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rc = cli.main(args)
    out = capsys.readouterr()
    return rc, out.out, out.err


# ------------------------------------------------------------------------------------------------- attenuation
@pytest.mark.parametrize("density", [-8.9, 0, 0.0, "-1", "abc", float("nan"), float("inf")])
def test_density_rejected(fake_xcom, density):
    with pytest.raises(ValueError, match="density"):
        sm.attenuation("Bi2O3", density, energy_keV=100, xcom=fake_xcom)


def test_density_numeric_string(fake_xcom):
    a = sm.attenuation("Bi2O3", "8.9", energy_keV=100, xcom=fake_xcom)
    b = sm.attenuation("Bi2O3", 8.9, energy_keV=100, xcom=fake_xcom)
    assert a.density_g_cm3 == 8.9 and a.thickness_cm == b.thickness_cm


def test_numeric_source(fake_xcom):
    with pytest.raises(TypeError, match="energy_keV="):
        sm.attenuation("Bi2O3", 8.9, source=100, xcom=fake_xcom)


@pytest.mark.parametrize("src,msg", [("-100 keV", "positive"), ("0 keV", "positive"),
                                     ("0.5 keV", "supported range of shieldmap"),
                                     ("1e9 keV", "supported range of shieldmap")])
def test_energy_range(src, msg):
    with pytest.raises(ValueError, match=msg):
        sources.get(src)
    assert sources.get("1.25 MeV").energy_keV[0] == 1250.0


def test_xray_default_target(fake_xcom, fake_air):
    kw = dict(source="RQR6", xcom=fake_xcom, air=fake_air)
    default = sm.attenuation("W", 19.25, **kw)
    explicit = sm.attenuation("W", 19.25, pb_target_mm=0.35, **kw)
    alias = sm.attenuation("W", 19.25, match_lead_mm=0.35, **kw)
    assert default.pb_target_mm == 0.35 and default.transmission == explicit.transmission == alias.transmission
    assert default.mass_thickness_g_cm2 == explicit.mass_thickness_g_cm2
    t = sm.attenuation("W", 19.25, transmission=0.01, **kw)
    assert t.transmission == 0.01 and t.pb_target_mm is None
    with pytest.raises(ValueError, match="not both"):
        sm.attenuation("W", 19.25, transmission=0.01, pb_target_mm=0.35, **kw)
    # radionuclides and single energies keep T = 0.01
    assert sm.attenuation("W", 19.25, energy_keV=100, xcom=fake_xcom).transmission == 0.01


def test_cli_attenuation_checks(capsys):
    rc, _, err = _run(capsys, ["attenuation", "Bi2O3", "--density", "-8.9", "--energy", "100"])
    assert rc == 2 and "positive" in err
    rc, _, err = _run(capsys, ["attenuation", "Bi2O3", "--density", "0", "--energy", "100"])
    assert rc == 2 and "positive" in err
    rc, _, err = _run(capsys, ["attenuation", "Bi2O3", "--density", "8.9", "--energy", "-100"])
    assert rc == 2 and "positive" in err


def test_cli_attenuation_alias_and_hint(capsys, monkeypatch, fake_xcom, fake_air):
    att_mod = importlib.import_module("shieldmap.attenuation")
    real = att_mod.attenuation
    monkeypatch.setattr(att_mod, "attenuation", lambda *a, **k: real(*a, xcom=fake_xcom, air=fake_air, **k))
    rc, out, err = _run(capsys, ["attenuation", "W", "--source", "RQR6", "--match-lead-mm", "0.35", "--json"])
    rc2, out2, _ = _run(capsys, ["attenuation", "W", "--source", "RQR6", "--json"])
    assert rc == rc2 == 0 and out == out2 and '"pb_target_mm": 0.35' in out
    assert "--density" in err
    rc, _, err = _run(capsys, ["attenuation", "W", "--density", "19.25", "--source", "RQR6"])
    assert rc == 0 and "note" not in err


# ------------------------------------------------------------------------------------------------- requirements
def test_requirement_aliases():
    assert parse_requirement("band_gap>=3.1eV") == parse_requirement("band_gap>=3.1") == {"min_band_gap_eV": 3.1}
    assert parse_requirement("abundance>=1ppm") == {"min_abundance_ppm": 1.0}
    assert parse_requirement("exclude_W") == parse_requirement("exclude=w") == {"exclude_elements": ("W",)}
    assert parse_requirement("exclude_hydrogen") == {"exclude_hydrogen": True}
    assert parse_requirement("cubic") == {"cubic": True}
    assert str(requirements_from(["cubic"])) == "cubic"


@pytest.mark.parametrize("text,msg", [("exclude=Xx", "unknown element symbol 'Xx'"),
                                      ("exclude=Wo", "unknown element symbol 'Wo'"), ("exclude=", "cannot read"),
                                      ("practical", "is a set"), ("band_gap>=3.1.2", "cannot read"),
                                      ("icsd_entries>=2.5", "accepted")])
def test_requirement_errors(text, msg):
    with pytest.raises(ValueError, match=msg):
        parse_requirement(text)


def test_cubic_mask(ci_table):
    s = sm.select(requirements_from(["cubic"]), polymorphs="all", artefact_screened=False, df=ci_table)
    assert len(s) == int((ci_table["crystal_system"] == "Cubic").sum()) > 0


def test_requirements_argument_forms(ci_table):
    f = sm.frontier("Cs-137", requirements=requirements_from(["practical", "band_gap>=3.1"]), df=ci_table)
    assert sm.frontier("Cs-137", requirements="band_gap>=3.1", df=ci_table) == f
    assert sm.frontier("Cs-137", requirements=["practical", "band_gap>=3.1"], df=ci_table) == f
    assert sm.frontier("Cs-137", requirements=["band_gap>=3.1"], df=ci_table) == f
    exact = sm.frontier("Cs-137", requirements=["none", "band_gap>=3.1"], df=ci_table)
    assert exact.requirements == "band_gap>=3.1"
    assert as_requirements("none") == sm.NONE and as_requirements(PRACTICAL) is PRACTICAL
    assert len(sm.select("band_gap>=3.1", df=ci_table)) == len(sm.select(
        requirements_from(["practical", "band_gap>=3.1"]), df=ci_table))
    assert len(sm.rank("Cs-137", requirements="band_gap>=3.1", n=2, df=ci_table)) == 2
    for bad in (3, {"lead_free": True}, ["lead_free", 1]):
        with pytest.raises(TypeError):
            sm.frontier("Cs-137", requirements=bad, df=ci_table)
    p = sm.price("band_gap>=3.1", given="practical", source="Cs-137", df=ci_table)
    assert round(100 * p.price) == 135
    assert isinstance(Requirements(), Requirements)


def test_rank_n(ci_table):
    for n in (0, -3, 1.5, True):
        with pytest.raises(ValueError, match="at least 1"):
            sm.rank("Cs-137", n=n, df=ci_table)


# ------------------------------------------------------------------------------------------------- query / price
def test_cli_query_adds_to_practical(capsys):
    d = ["--data-dir", str(CI_DIR), "--source", "Cs-137", "-n", "2"]
    _, plain, _ = _run(capsys, ["query", "-r", "band_gap>=3.1"] + d)
    _, both, _ = _run(capsys, ["query", "-r", "practical", "-r", "band_gap>=3.1"] + d)
    assert plain == both and "non_radioactive & lead_free & stable & observed & band_gap>=3.1;" in plain
    _, none, _ = _run(capsys, ["query", "-r", "none", "-r", "band_gap>=3.1"] + d)
    _, nop, _ = _run(capsys, ["query", "--no-practical", "-r", "band_gap>=3.1"] + d)
    assert none == nop and none.startswith("# Cs-137, thickness; band_gap>=3.1;")
    _, default, _ = _run(capsys, ["query"] + d)
    assert "non_radioactive & lead_free & stable & observed;" in default


def test_cli_query_checks(capsys):
    d = ["--data-dir", str(CI_DIR), "--source", "Cs-137"]
    for n in ("0", "-3"):
        rc, out, err = _run(capsys, ["query", "-n", n] + d)
        assert rc == 2 and "at least 1" in err and out == ""
    rc, out, err = _run(capsys, ["query", "-r", "band_gap>=20"] + d)
    assert rc == 1 and "no crystal meets" in err and "Empty DataFrame" not in out
    rc, _, err = _run(capsys, ["query", "-r", "exclude=Xx"] + d)
    assert rc == 2 and "unknown element symbol" in err


def test_cli_price_spellings(capsys):
    d = ["--data-dir", str(CI_DIR), "--source", "Cs-137", "--json"]
    import json
    rc, out, _ = _run(capsys, ["price", "band_gap>=3.1eV", "abundance>=1ppm", "exclude_W"] + d)
    j = json.loads(out)
    assert rc == 0 and [round(100 * x["price"]) for x in j] == [135, 23, 0]
    assert [x["requirement"] for x in j] == ["band_gap>=3.1", "abundance>=1", "exclude=W"]
    rc, _, err = _run(capsys, ["price", "practical", "--source", "Cs-137", "--data-dir", str(CI_DIR)])
    assert rc == 2 and "is a set" in err
    rc, _, err = _run(capsys, ["price", "nonsense", "--source", "Cs-137", "--data-dir", str(CI_DIR)])
    assert rc == 2 and "accepted:" in err and "band_gap>=3.1eV" in err


def test_help_strings(capsys):
    for cmd, opts in (("attenuation", ["--transmission", "--data-dir", "--json", "--pb-target-mm"]),
                      ("query", ["--basis", "--polymorphs", "--no-practical"]), ("price", ["--basis", "--given"])):
        with pytest.raises(SystemExit):
            cli.main([cmd, "--help"])
        out = capsys.readouterr().out
        assert "--match-lead-mm" not in out
        assert all(o in out for o in opts)
        assert math.isfinite(len(out))
    with pytest.raises(SystemExit):
        cli.main(["build", "--help"])
    assert "--data-dir rules" not in capsys.readouterr().out
