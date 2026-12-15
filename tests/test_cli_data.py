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
    rec = {"doi": "10.5281/zenodo.0", "files": [{"key": data.CRYSTALS_FILE,
                                                 "links": {"self": src.as_uri()}}]}
    monkeypatch.setattr(data, "latest_record", lambda *a, **k: rec)
    monkeypatch.delenv("SHIELDMAP_DATA_DIR", raising=False)
    with pytest.raises(data.DataNotFound, match="SHA-256"):
        data.crystals_path()
    rec["files"] = []
    with pytest.raises(data.DataNotFound, match="has no file"):
        data.crystals_path()


def test_pinned_checksum_format():
    assert len(data.PINNED_SHA256[data.CRYSTALS_FILE]) == 64
    assert data.DATA_CONCEPT_DOI == "10.5281/zenodo.23430619"
