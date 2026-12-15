"""The crystals table of the map, from the shieldmap data record on Zenodo.

Where the table is read from, in order:

1. the ``data_dir`` argument of a function (a folder holding ``shieldmap_crystals.parquet``);
2. the environment variable ``SHIELDMAP_DATA_DIR`` (same layout);
3. the local cache, filled when the table is needed and not yet cached, from the latest version of the
   data record
   (concept DOI https://doi.org/10.5281/zenodo.23430619), with the file checked against the SHA-256 pinned in
   this release of shieldmap.

A table from 1 or 2 whose checksum differs from the pinned one is used with a warning (for example a table rebuilt
with ``shieldmap build``); a download whose checksum differs is rejected.
"""
from __future__ import annotations

import json
import os
import urllib.request
import warnings
from functools import lru_cache
from pathlib import Path

import pandas as pd

from shieldmap._cache import USER_AGENT, cache_dir, download, sha256_file

DATA_CONCEPT_DOI = "10.5281/zenodo.23430619"
DATA_CONCEPT_RECID = "23430619"
ZENODO_API = "https://zenodo.org/api/records/"
CRYSTALS_FILE = "shieldmap_crystals.parquet"
PINNED_SHA256 = {
    CRYSTALS_FILE: "ff2f2498ea2f50e5d508cfffcbce1f51241d57fdde65339399d3e444d396afd0",
}


class DataNotFound(RuntimeError):
    pass


def resolve_data_dir(data_dir: str | os.PathLike | None = None) -> Path | None:
    """The user-supplied data folder (argument, then SHIELDMAP_DATA_DIR), or None."""
    if data_dir is not None:
        return Path(data_dir)
    env = os.environ.get("SHIELDMAP_DATA_DIR")
    return Path(env) if env else None


def crystals_path(data_dir: str | os.PathLike | None = None, download_if_missing: bool = True) -> Path:
    d = resolve_data_dir(data_dir)
    if d is not None:
        p = d / CRYSTALS_FILE
        if not p.exists():
            raise DataNotFound(f"{p} not found (data_dir argument or SHIELDMAP_DATA_DIR)")
        _check_local(p)
        return p
    p = cache_dir() / "data" / CRYSTALS_FILE
    if p.exists() and sha256_file(p) == PINNED_SHA256[CRYSTALS_FILE]:
        return p
    if not download_if_missing:
        raise DataNotFound(f"{CRYSTALS_FILE} not in the cache ({p}); set SHIELDMAP_DATA_DIR or allow the download")
    return fetch_from_zenodo(CRYSTALS_FILE, p)


_checked: dict[Path, str] = {}


def _check_local(p: Path) -> None:
    key = p.resolve()
    stamp = f"{p.stat().st_size}:{p.stat().st_mtime_ns}"
    if _checked.get(key) == stamp:
        return
    if sha256_file(p) != PINNED_SHA256[CRYSTALS_FILE]:
        warnings.warn(f"{p} differs from the table pinned in this shieldmap release (SHA-256 "
                      f"{PINNED_SHA256[CRYSTALS_FILE][:12]}...): results may differ from the published map",
                      stacklevel=3)
    _checked[key] = stamp


def latest_record(timeout: float = 60.0) -> dict:
    """Metadata of the latest version of the data record (Zenodo REST API; the concept record id resolves to it)."""
    req = urllib.request.Request(ZENODO_API + DATA_CONCEPT_RECID, headers={"User-Agent": USER_AGENT,
                                                                           "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def fetch_from_zenodo(name: str, dest: Path) -> Path:
    rec = latest_record()
    files = {f["key"]: f for f in rec.get("files", [])}
    if name not in files:
        raise DataNotFound(f"the latest version of the data record (https://doi.org/{rec.get('doi')}) has no file "
                           f"{name}; set SHIELDMAP_DATA_DIR to a folder holding it")
    url = files[name]["links"]["self"]
    tmp = dest.with_name(dest.name + ".download")
    download(url, tmp, timeout=600.0)
    got = sha256_file(tmp)
    if got != PINNED_SHA256[name]:
        tmp.unlink()
        raise DataNotFound(f"{name} in https://doi.org/{rec.get('doi')} has SHA-256 {got}, not the one pinned in this "
                           "release of shieldmap; install a shieldmap release that matches that version of the data "
                           "record, or set SHIELDMAP_DATA_DIR")
    os.replace(tmp, dest)
    return dest


@lru_cache(maxsize=4)
def _read(path: str, columns: tuple | None) -> pd.DataFrame:
    return pd.read_parquet(path, columns=list(columns) if columns else None)


def load_crystals(data_dir: str | os.PathLike | None = None, columns=None) -> pd.DataFrame:
    """The crystals table (one row per Materials Project entry of the map) as a pandas DataFrame.

    The result is cached in memory per file; do not modify it in place.
    """
    p = crystals_path(data_dir)
    return _read(str(p.resolve()), tuple(columns) if columns else None)
