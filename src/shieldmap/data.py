"""The crystals table of the map, from the shieldmap data record on Zenodo.

Where the table is read from, in order:

1. the ``data_dir`` argument of a function (a folder holding ``shieldmap_crystals.parquet``);
2. the environment variable ``SHIELDMAP_DATA_DIR`` (same layout);
3. the local cache, filled when the table is needed and not yet cached. The file is downloaded from version 2.0 of
   the data record, the version this release of shieldmap is pinned to (https://doi.org/10.5281/zenodo.25225449).
   If that fails, the versions of the record (concept DOI https://doi.org/10.5281/zenodo.23430619) are searched
   for a file with the same name and size, and it is kept only if its SHA-256 equals the pinned one. Later
   versions of the data record therefore never change the numbers of this release.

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
DATA_VERSION = "2.0"
DATA_VERSION_DOI = "10.5281/zenodo.25225449"
DATA_VERSION_RECID = "25225449"
ZENODO_API = "https://zenodo.org/api/records/"
ZENODO_RECORDS = "https://zenodo.org/records/"
CRYSTALS_FILE = "shieldmap_crystals.parquet"
PINNED_SHA256 = {
    CRYSTALS_FILE: "ff2f2498ea2f50e5d508cfffcbce1f51241d57fdde65339399d3e444d396afd0",
}
PINNED_SIZE = {
    CRYSTALS_FILE: 74_370_688,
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


def pinned_url(name: str) -> str:
    """Download URL of a file in the version of the data record this release is pinned to."""
    return f"{ZENODO_RECORDS}{DATA_VERSION_RECID}/files/{name}?download=1"


def record_versions(timeout: float = 60.0) -> list[dict]:
    """Metadata of the published versions of the data record (Zenodo REST API)."""
    url = f"{ZENODO_API}{DATA_CONCEPT_RECID}/versions?allversions=true&size=100"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8"))
    return list(data.get("hits", {}).get("hits", []))


def _files(rec: dict) -> list[dict]:
    f = rec.get("files", [])
    if isinstance(f, dict):                    # {"entries": {...}} in some API responses
        f = list(f.get("entries", {}).values())
    return list(f)


def _keep_if_pinned(tmp: Path, name: str, dest: Path) -> bool:
    if sha256_file(tmp) == PINNED_SHA256[name]:
        os.replace(tmp, dest)
        return True
    tmp.unlink()
    return False


def fetch_from_zenodo(name: str, dest: Path) -> Path:
    """Download ``name`` into ``dest``: from the pinned version of the data record, else from any version of the
    record that holds a file with the pinned SHA-256."""
    tmp = dest.with_name(dest.name + ".download")
    problems = []
    try:
        download(pinned_url(name), tmp, timeout=600.0)
        if _keep_if_pinned(tmp, name, dest):
            return dest
        problems.append(f"the file in version {DATA_VERSION} has a different SHA-256")
    except OSError as e:
        problems.append(f"version {DATA_VERSION} could not be read ({e})")
    try:
        versions = record_versions()
    except (OSError, ValueError) as e:
        versions = []
        problems.append(f"the list of versions could not be read ({e})")
    candidates = 0
    for rec in versions:
        for f in _files(rec):
            if (f.get("key") or f.get("filename")) != name:
                continue
            size = f.get("size", f.get("filesize"))
            if size is not None and int(size) != PINNED_SIZE[name]:
                continue
            candidates += 1
            url = (f.get("links") or {}).get("self") or f"{ZENODO_RECORDS}{rec.get('id')}/files/{name}?download=1"
            try:
                download(url, tmp, timeout=600.0)
            except OSError as e:
                problems.append(f"record {rec.get('id')} could not be read ({e})")
                continue
            if _keep_if_pinned(tmp, name, dest):
                return dest
            problems.append(f"the file in record {rec.get('id')} has a different SHA-256")
    if versions and not candidates:
        problems.append(f"no published version holds {name} of the pinned size")
    raise DataNotFound(
        f"could not download {name} with the SHA-256 pinned in this release of shieldmap "
        f"({PINNED_SHA256[name][:12]}...) from version {DATA_VERSION} of the data record "
        f"(https://doi.org/{DATA_VERSION_DOI}) or from any version of the record "
        f"(https://doi.org/{DATA_CONCEPT_DOI}): {'; '.join(problems)}. Download the file by hand and set "
        "SHIELDMAP_DATA_DIR (or data_dir= / --data-dir) to the folder holding it")


@lru_cache(maxsize=4)
def _read(path: str, columns: tuple | None) -> pd.DataFrame:
    try:
        return pd.read_parquet(path, columns=list(columns) if columns else None)
    except (KeyError, ImportError):
        raise
    except Exception as e:  # pyarrow raises its own error types for damaged files
        raise DataNotFound(f"cannot read {path} as the crystals table ({type(e).__name__}: {e}); delete it to "
                           "download it again, or point SHIELDMAP_DATA_DIR to a good copy") from None


def load_crystals(data_dir: str | os.PathLike | None = None, columns=None) -> pd.DataFrame:
    """The crystals table (one row per Materials Project entry of the map) as a pandas DataFrame.

    The result is cached in memory per file; do not modify it in place.
    """
    p = crystals_path(data_dir)
    return _read(str(p.resolve()), tuple(columns) if columns else None)
