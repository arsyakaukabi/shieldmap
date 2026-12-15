"""Command line and data resolution (offline)."""
import json
import warnings
from pathlib import Path

import pytest

import shieldmap as sm
from shieldmap import cli, data

CI_DIR = Path(__file__).parent / "fixtures" / "ci_data"


def _run(capsys, args):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rc = cli.main(args)
    out = capsys.readouterr()
    return rc, out.out, out.err


def test_cli_version(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--version"])
    assert sm.__version__ in capsys.readouterr().out


def test_cli_query(capsys):
    rc, out, _ = _run(capsys, ["query", "--source", "Cs-137", "-n", "3", "--data-dir", str(CI_DIR)])
    assert rc == 0 and "mp-101" in out and "Ir" in out
    rc, out, _ = _run(capsys, ["query", "--source", "Co-60", "--basis", "mass_thickness", "-r", "practical",
                               "-r", "band_gap>=3.1", "--json", "--data-dir", str(CI_DIR)])
    j = json.loads(out)
    assert rc == 0 and j["rows"][0]["formula"] == "BiOF" and "no_hydrogen" in j["requirements"]


def test_cli_price(capsys):
    rc, out, _ = _run(capsys, ["price", "band_gap>=3.1", "abundance>=1", "--source", "Cs-137",
                               "--data-dir", str(CI_DIR), "--json"])
    j = json.loads(out)
    assert rc == 0 and [round(100 * x["price"]) for x in j] == [135, 23]
    rc, out, _ = _run(capsys, ["price", "lead_free", "--source", "Co-60", "--basis", "mass_thickness",
                               "--hydrogen", "include", "--data-dir", str(CI_DIR)])
    assert rc == 0 and "H5NO" in out


def test_cli_error(capsys):
    rc, _, err = _run(capsys, ["price", "cheap", "--source", "Cs-137", "--data-dir", str(CI_DIR)])
    assert rc == 2 and "cannot read requirement" in err


def test_data_dir_env(monkeypatch):
    monkeypatch.setenv("SHIELDMAP_DATA_DIR", str(CI_DIR))
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        data._checked.clear()
        p = data.crystals_path()
    assert p == CI_DIR / data.CRYSTALS_FILE
    assert any("differs from the table pinned" in str(x.message) for x in w)


def test_data_dir_missing(tmp_path):
    with pytest.raises(data.DataNotFound):
        data.crystals_path(tmp_path)


def test_download_checksum(monkeypatch, tmp_path):
    """A downloaded file whose SHA-256 differs from the pinned one is rejected (no network: Zenodo is faked)."""
    src = tmp_path / "remote.parquet"
    src.write_bytes(b"not the table")
    monkeypatch.setattr(data, "pinned_url", lambda name: src.as_uri())
    rec = {"id": 1, "files": [{"key": data.CRYSTALS_FILE, "links": {"self": src.as_uri()}}]}
    monkeypatch.setattr(data, "record_versions", lambda *a, **k: [rec])
    monkeypatch.delenv("SHIELDMAP_DATA_DIR", raising=False)
    with pytest.raises(data.DataNotFound, match="SHA-256") as e:
        data.crystals_path()
    assert data.DATA_VERSION_DOI in str(e.value) and data.DATA_CONCEPT_DOI in str(e.value)
    rec["files"] = []
    with pytest.raises(data.DataNotFound, match="no published version holds"):
        data.crystals_path()


def test_download_pinned_version_then_fallback(monkeypatch, tmp_path):
    """The pinned version record is tried before the others; if it fails, any version holding a file with the
    pinned SHA-256 is used, and files of another size are not downloaded."""
    good = tmp_path / "good.parquet"
    good.write_bytes(b"the pinned table")
    other = tmp_path / "other.parquet"
    other.write_bytes(b"a later table of another size")
    monkeypatch.setitem(data.PINNED_SHA256, data.CRYSTALS_FILE, data.sha256_file(good))
    monkeypatch.setitem(data.PINNED_SIZE, data.CRYSTALS_FILE, good.stat().st_size)
    monkeypatch.delenv("SHIELDMAP_DATA_DIR", raising=False)
    # 1. the pinned version works
    monkeypatch.setattr(data, "pinned_url", lambda name: good.as_uri())
    monkeypatch.setattr(data, "record_versions", lambda *a, **k: pytest.fail("versions read although not needed"))
    p = data.crystals_path()
    assert p.read_bytes() == good.read_bytes()
    p.unlink()
    # 2. the pinned version is missing: the versions are searched
    monkeypatch.setattr(data, "pinned_url", lambda name: (tmp_path / "missing.parquet").as_uri())
    recs = [{"id": 3, "files": [{"key": data.CRYSTALS_FILE, "size": other.stat().st_size,
                                 "links": {"self": (tmp_path / "never-read").as_uri()}}]},
            {"id": 2, "files": [{"key": data.CRYSTALS_FILE, "size": good.stat().st_size,
                                 "links": {"self": good.as_uri()}}]}]
    monkeypatch.setattr(data, "record_versions", lambda *a, **k: recs)
    p = data.crystals_path()
    assert p.read_bytes() == good.read_bytes()
    p.unlink()


def test_pinned_checksum_format():
    assert len(data.PINNED_SHA256[data.CRYSTALS_FILE]) == 64
    assert data.DATA_CONCEPT_DOI == "10.5281/zenodo.23430619"
    assert data.DATA_VERSION_DOI == "10.5281/zenodo.25225449"
    assert data.pinned_url(data.CRYSTALS_FILE) == ("https://zenodo.org/records/25225449/files/"
                                                   "shieldmap_crystals.parquet?download=1")


def test_damaged_table(tmp_path):
    (tmp_path / data.CRYSTALS_FILE).write_bytes(b"\x00" * 1000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(data.DataNotFound, match="cannot read"):
            sm.load_crystals(tmp_path)
